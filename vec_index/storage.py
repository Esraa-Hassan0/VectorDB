"""Low-level file I/O plus an optional byte-read tracker.

Every index read goes through :func:`pread` or :func:`open_binary`, so the
self-audit in the CLI can compare the ``bytes_read`` counter returned by
retrieval against the bytes actually requested from the OS.
"""

import os

_tracking = False
_tracked_bytes = 0


def start_tracking() -> None:
    """Reset and enable byte accounting for subsequent reads."""
    global _tracking, _tracked_bytes
    _tracking = True
    _tracked_bytes = 0


def stop_tracking() -> int:
    """Disable accounting and return the bytes recorded so far."""
    global _tracking
    _tracking = False
    return _tracked_bytes


def tracked_bytes() -> int:
    """Bytes requested through this module since :func:`start_tracking`."""
    return _tracked_bytes


def _record(size: int) -> None:
    global _tracked_bytes
    if _tracking:
        _tracked_bytes += size


def pread(fd: int, size: int, offset: int) -> bytes:
    """Portable positional read for Windows/Linux."""
    if hasattr(os, "pread"):
        data = os.pread(fd, size, offset)
    else:
        os.lseek(fd, offset, os.SEEK_SET)
        data = os.read(fd, size)
    _record(len(data))
    return data


class CountingFile:
    """Minimal file wrapper that records bytes consumed by ``.read()``."""

    def __init__(self, handle):
        self._handle = handle

    def read(self, size: int = -1) -> bytes:
        data = self._handle.read(size)
        _record(len(data))
        return data

    def write(self, data) -> int:
        return self._handle.write(data)

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self._handle.close()


def open_binary(path: str, mode: str = "rb") -> CountingFile:
    """Open ``path`` wrapped in :class:`CountingFile` (reads are tracked)."""
    return CountingFile(open(path, mode))
