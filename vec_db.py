"""
vec_db.py -- a disk-based approximate nearest neighbour (ANN) index.

Design in one paragraph: vectors live in a flat fixed-width file
(`OpenSubtitles_en_20M_emb_64.dat`). Offline, we build a two-level (super -> child) k-means
index over a PCA-rotated copy of the data, quantize the centroids to int8,
encode every vector's residual with 16-byte residual PQ, and physically
sort rows by cluster so a query reads contiguous blocks. At query time the
same normalize -> rotate -> coarse scan -> PQ scan -> shortlist -> exact
re-rank pipeline runs with zero caching, and every disk read is counted
against `bytes_read` for grading.

This module is the public entry point. The implementation lives in the
`vec_index` package:

  config.py    layout constants and on-disk record formats
  storage.py   positional I/O and the optional byte-read tracker
  database.py  the public `VecDB` facade (paths, row I/O, delegation)
  build.py     offline 8-step index build
  search.py    query pipeline (`retrieve_one` / `retrieve`)
  text.py      row-ID -> sentence lookup
  cli.py       self-audit demo

Run `python vec_db.py` to self-audit that `bytes_read` matches real OS reads.
"""

from vec_index import (
    C_COST,
    DIMENSION,
    FLOAT32_VECTOR_BYTES,
    M_SUBSPACES,
    ROW_BYTES,
    SUB_DIM,
    VecDB,
    fetch_sentences_by_ids,
    open_binary,
    pread,
    retrieve,
    retrieve_one,
    start_tracking,
    stop_tracking,
    tracked_bytes,
)

# Backwards-compatible alias for the old private helper name.
_pread = pread

__all__ = [
    "C_COST",
    "DIMENSION",
    "FLOAT32_VECTOR_BYTES",
    "M_SUBSPACES",
    "ROW_BYTES",
    "SUB_DIM",
    "VecDB",
    "fetch_sentences_by_ids",
    "open_binary",
    "pread",
    "retrieve",
    "retrieve_one",
    "start_tracking",
    "stop_tracking",
    "tracked_bytes",
]


if __name__ == "__main__":
    from vec_index.cli import main

    raise SystemExit(main())
