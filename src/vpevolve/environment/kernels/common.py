"""Durable, content-bound local state for the server-owned hotspot experiment."""

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path


def utcnow():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name("." + path.name + ".tmp")
    with temp.open("w") as stream:
        json.dump(value, stream, indent=2, sort_keys=True, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    descriptor = os.open(str(path.parent), os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def once(path, value):
    if Path(path).exists():
        require(load(path) == value, "immutable_content_changed:" + str(path))
    else:
        write(path, value)


def reference(path):
    return {"path": str(path), "sha256": sha(path)}


def verify_ref(ref):
    require(sha(ref["path"]) == ref["sha256"], "source_hash_changed:" + ref["path"])
    return Path(ref["path"])


class Ledger:
    """Persist intent before the API; an ambiguous intent never resubmits itself."""

    def __init__(self, path, config_hash, limits):
        self.path = Path(path)
        self.data = (
            load(path)
            if self.path.exists()
            else {
                "schema": "vpevolve.ledger/v1",
                "configuration_sha256": config_hash,
                "limits": limits,
                "entries": {},
                "events": [],
            }
        )
        require(self.data["configuration_sha256"] == config_hash, "configuration_drift")
        require(self.data["limits"] == limits, "budget_drift")

    def event(self, kind, payload):
        previous = self.data["events"][-1]["sha256"] if self.data["events"] else None
        event = {
            "sequence": len(self.data["events"]) + 1,
            "time_utc": utcnow(),
            "kind": kind,
            "payload": payload,
            "previous_sha256": previous,
        }
        event["sha256"] = digest(event)
        self.data["events"].append(event)
        write(self.path, self.data)

    def reserve(self, key, kind, request):
        require(key not in self.data["entries"], "duplicate_intent:" + key)
        used = sum(x["kind"] == kind for x in self.data["entries"].values())
        require(used < self.data["limits"][kind], "budget_exhausted:" + kind)
        self.data["entries"][key] = {
            "kind": kind,
            "status": "intent",
            "request": request,
            "request_sha256": digest(request),
            "reserved_at_utc": utcnow(),
        }
        self.event("reserved", {"key": key, "kind": kind})

    def receipt(self, key, value):
        entry = self.data["entries"][key]
        require(entry["status"] == "intent", "receipt_state_mismatch")
        entry.update(status="running", receipt=value)
        self.event("receipt", {"key": key, "receipt_sha256": digest(value)})

    def cancelled_before_call(self, key, reason):
        entry = self.data["entries"][key]
        require(entry["status"] == "intent", "cancel_requires_uncalled_intent")
        entry.update(
            status="cancelled_before_call", actual_call_made=False, reason=reason
        )
        self.event("cancelled_before_call", {"key": key, "reason": reason})

    def complete(self, key, result):
        entry = self.data["entries"][key]
        if entry["status"] == "complete":
            require(entry["result"] == result, "completed_result_changed")
            return
        require(
            entry["status"] in ("running", "finalizing"), "completion_state_mismatch"
        )
        entry.update(status="complete", result=result, completed_at_utc=utcnow())
        self.event("complete", {"key": key, "result_sha256": digest(result)})
