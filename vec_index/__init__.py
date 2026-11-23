"""Disk-based two-level IVF-PQ approximate nearest neighbour index.

The package is split by responsibility:

  config.py    layout constants and on-disk record formats
  storage.py   positional I/O and the optional byte-read tracker
  build.py     offline 8-step index build
  search.py    query pipeline (``retrieve_one`` / ``retrieve``)
  text.py      row-ID -> sentence lookup
  cli.py       self-audit demo

The public ``VecDB`` facade (paths, row I/O, pipeline delegation) lives in the
top-level ``vec_db.py`` entry point.
"""

from .config import (
    C_COST,
    DIMENSION,
    FLOAT32_VECTOR_BYTES,
    M_SUBSPACES,
    ROW_BYTES,
    SUB_DIM,
)
from .search import retrieve, retrieve_one
from .storage import open_binary, pread, start_tracking, stop_tracking, tracked_bytes
from .text import fetch_sentences_by_ids

__all__ = [
    "C_COST",
    "DIMENSION",
    "FLOAT32_VECTOR_BYTES",
    "M_SUBSPACES",
    "ROW_BYTES",
    "SUB_DIM",
    "fetch_sentences_by_ids",
    "open_binary",
    "pread",
    "retrieve",
    "retrieve_one",
    "start_tracking",
    "stop_tracking",
    "tracked_bytes",
]
