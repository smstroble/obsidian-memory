"""Cross-platform re-entrant advisory file locking (stdlib only, zero ML imports)."""

from __future__ import annotations

import contextlib
import hashlib
import os
import sys
import tempfile
import threading
import time
from collections.abc import Iterator
from pathlib import Path

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

_LOCKS_GUARD = threading.Lock()
_THREAD_LOCKS: dict[Path, threading.Lock] = {}
_LOCAL_STATE = threading.local()


def _get_thread_lock(lock_path: Path) -> threading.Lock:
    with _LOCKS_GUARD:
        lock = _THREAD_LOCKS.get(lock_path)
        if lock is None:
            lock = threading.Lock()
            _THREAD_LOCKS[lock_path] = lock
        return lock


def _held_depths() -> dict[Path, int]:
    depths = getattr(_LOCAL_STATE, "depths", None)
    if depths is None:
        depths = {}
        _LOCAL_STATE.depths = depths
    return depths


def vault_lock_path(vault_root: Path, data_dir: Path | None = None) -> Path:
    """Return an external lockfile path for vault mutations (never inside the vault)."""
    if data_dir is not None:
        return data_dir / ".vault.lock"
    digest = hashlib.sha256(str(vault_root.resolve()).encode("utf-8")).hexdigest()[:16]
    return Path(tempfile.gettempdir()) / f"obsidian-memory-{digest}.lock"


def _acquire_os_lock(fd: int, timeout: float) -> None:
    deadline = time.monotonic() + max(timeout, 0.0)
    delay = 0.005
    while True:
        try:
            if sys.platform == "win32":
                os.lseek(fd, 0, os.SEEK_SET)
                msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
            else:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return
        except OSError as exc:
            if time.monotonic() >= deadline:
                raise TimeoutError(
                    f"Timed out waiting for advisory file lock after {timeout:.1f}s"
                ) from exc
            time.sleep(delay)
            delay = min(delay * 1.5, 0.05)


def _release_os_lock(fd: int) -> None:
    try:
        if sys.platform == "win32":
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            fcntl.flock(fd, fcntl.LOCK_UN)
    except OSError:
        pass


@contextlib.contextmanager
def file_lock(lock_path: Path, timeout: float = 10.0) -> Iterator[None]:
    """Acquire a re-entrant in-process + cross-process exclusive lock on lock_path."""
    resolved = lock_path.resolve()
    depths = _held_depths()
    current = depths.get(resolved, 0)
    if current > 0:
        depths[resolved] = current + 1
        try:
            yield
        finally:
            depths[resolved] -= 1
        return

    tlock = _get_thread_lock(resolved)
    acquired_thread = tlock.acquire(timeout=max(timeout, 0.0))
    if not acquired_thread:
        raise TimeoutError(
            f"Timed out waiting for in-process lock on {resolved} after {timeout:.1f}s"
        )

    fd: int | None = None
    os_locked = False
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(resolved), os.O_CREAT | os.O_RDWR, 0o600)
        if sys.platform == "win32":
            # Ensure at least 1 byte exists for msvcrt.locking on Windows.
            if os.fstat(fd).st_size == 0:
                os.write(fd, b"\0")
        _acquire_os_lock(fd, timeout=timeout)
        os_locked = True
        depths[resolved] = 1
        yield
    finally:
        if depths.get(resolved, 0) > 0:
            depths[resolved] -= 1
            if depths[resolved] == 0:
                depths.pop(resolved, None)
        if fd is not None:
            if os_locked:
                _release_os_lock(fd)
            try:
                os.close(fd)
            except OSError:
                pass
        tlock.release()
