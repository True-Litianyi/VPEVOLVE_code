"""Process-level Calibre admission; shared installation, independent job directories."""

import fcntl
import json
import time
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def slot(pool, limit, timeout=300):
    if type(limit) is not int or limit < 1:
        raise ValueError("invalid_concurrency_limit")
    root = Path(pool)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "configuration.lock").open("a+") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX)
        contract = root / "limit.json"
        if contract.exists() and json.loads(contract.read_text()) != {"limit": limit}:
            raise ValueError(
                "resource_pool_limit_changed_use_new_pool_after_all_jobs_finish"
            )
        contract.write_text(json.dumps({"limit": limit}))
    start = time.monotonic()
    handle = None
    while handle is None:
        for i in range(limit):
            candidate = (root / f"{i}.lock").open("a+")
            try:
                fcntl.flock(candidate, fcntl.LOCK_EX | fcntl.LOCK_NB)
                handle = candidate
                break
            except BlockingIOError:
                candidate.close()
        if handle is None:
            if time.monotonic() - start >= timeout:
                raise TimeoutError("calibre_capacity_wait_timeout")
            time.sleep(0.1)
    try:
        yield
    finally:
        fcntl.flock(handle, fcntl.LOCK_UN)
        handle.close()
