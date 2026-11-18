"""Small timestamped step logger shared by the build and retrieval paths."""

import time


def step_logger(tag: str, precision: int = 2):
    """Return a ``log(message)`` function that reports elapsed time."""
    start = time.perf_counter()

    def log(message: str) -> None:
        elapsed = time.perf_counter() - start
        print(f"[{tag}] {message} ({elapsed:.{precision}f}s)", flush=True)

    return log
