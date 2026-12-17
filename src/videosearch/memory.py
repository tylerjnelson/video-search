"""Give freed memory back to the operating system after a model is unloaded.

glibc keeps memory that Python and torch have freed in its own arenas, so a process that
loaded and dropped a multi-gigabyte model still shows gigabytes in use. `malloc_trim(0)`
hands the free parts of every arena back. Elsewhere (no glibc) this does nothing."""
from __future__ import annotations

import ctypes
import ctypes.util
import gc
import logging

log = logging.getLogger(__name__)

_libc: ctypes.CDLL | None | bool = False   # False = not looked up yet, None = unavailable


def _malloc_trim():
    global _libc
    if _libc is False:
        _libc = None
        name = ctypes.util.find_library("c")
        if name:
            try:
                lib = ctypes.CDLL(name)
                lib.malloc_trim  # noqa: B018  (glibc only)
                _libc = lib
            except (OSError, AttributeError):
                pass
    return None if _libc is None else _libc.malloc_trim


def release() -> bool:
    """Collect garbage, free cached GPU memory and return free heap memory to the OS.
    True when the heap trim ran."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass
    trim = _malloc_trim()
    if trim is None:
        return False
    try:
        trim(0)
        return True
    except Exception:
        log.debug("malloc_trim failed", exc_info=True)
        return False
