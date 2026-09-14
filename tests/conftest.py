"""Shared fixtures and guards.

The cyber range is a SINGLE shared resource per replica. Tests that reset it will corrupt a
training run in flight (and the training run will corrupt them), so range-touching tests skip
while a run holds the lock. `train/train.py` writes the lock on start and clears it on exit.
"""
import os
from pathlib import Path

import pytest

LOCK = Path(__file__).resolve().parent.parent / "runs" / ".range.lock"


def range_is_busy() -> tuple[bool, str]:
    if os.environ.get("CYBERRL_IGNORE_RANGE_LOCK"):
        return False, ""
    if not LOCK.exists():
        return False, ""
    try:
        pid = int(LOCK.read_text().split()[0])
    except (ValueError, IndexError, OSError):
        return False, ""
    try:
        os.kill(pid, 0)                      # signal 0 = liveness probe only
    except ProcessLookupError:
        LOCK.unlink(missing_ok=True)         # stale lock from a crashed run
        return False, ""
    except PermissionError:
        pass
    return True, f"a training run (pid {pid}) holds the cyber range"


@pytest.fixture(autouse=True)
def _skip_when_range_busy(request):
    """Skip range-touching tests while a training run owns the range."""
    if request.node.get_closest_marker("range") is None and \
       "exploit_chain" not in str(request.node.fspath):
        return
    busy, why = range_is_busy()
    if busy:
        pytest.skip(f"{why}; set CYBERRL_IGNORE_RANGE_LOCK=1 to override")
