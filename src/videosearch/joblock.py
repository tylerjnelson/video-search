"""One job at a time across processes: a lock file in the data folder.

The CLI commands that change the index (`ingest`, `caption`, `embed`) and the service's
background jobs all take this lock, so a command-line run and a web-started run never
overlap. It is an `flock` on `<data>/job.lock`, so the operating system drops it if the
holder dies. The holder writes who it is into the file, only to give a useful message.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from pathlib import Path

LOCK_NAME = "job.lock"


class JobBusy(Exception):
    """Another job holds the lock."""


class JobLock:
    def __init__(self, data_dir: Path):
        self.path = Path(data_dir) / LOCK_NAME
        self._fd: int | None = None

    def holder(self) -> str:
        """Description of the current holder, e.g. "ingest (pid 123)"; best effort."""
        try:
            info = json.loads(self.path.read_text(encoding="utf-8") or "{}")
            return f"{info.get('kind', 'a job')} (pid {info.get('pid', '?')})"
        except (OSError, ValueError):
            return "another job"

    def acquire(self, kind: str) -> None:
        """Take the lock or raise `JobBusy`; never waits."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            os.close(fd)
            raise JobBusy(f"another job is already running: {self.holder()}") from None
        os.ftruncate(fd, 0)
        os.write(fd, json.dumps({"kind": kind, "pid": os.getpid(), "started": time.time()}).encode())
        self._fd = fd

    def release(self) -> None:
        if self._fd is not None:
            os.close(self._fd)  # closing drops the flock
            self._fd = None

    def held_elsewhere(self) -> bool:
        """True if someone (another holder object or process) holds the lock right now."""
        if self._fd is not None or not self.path.exists():
            return False
        fd = os.open(self.path, os.O_RDONLY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except OSError:
            return True
        finally:
            os.close(fd)
        return False

    def __enter__(self) -> "JobLock":
        return self

    def __exit__(self, *exc) -> None:
        self.release()


def job_lock(data_dir: Path, kind: str) -> JobLock:
    """Acquire the lock and return it (use as a context manager); raises `JobBusy`."""
    lock = JobLock(data_dir)
    lock.acquire(kind)
    return lock
