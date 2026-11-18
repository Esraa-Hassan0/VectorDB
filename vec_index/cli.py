"""Self-audit demo: embed a text query and verify the byte accounting."""

from __future__ import annotations

import os
import sys
import time

import numpy as np

from .config import (
    C_COST,
    DIMENSION,
    FLOAT32_VECTOR_BYTES,
)
from .database import VecDB
from .storage import start_tracking, stop_tracking
from .text import fetch_sentences_by_ids

DEFAULT_DB_PATH = "OpenSubtitles_en_20M_emb_64.dat"
# Must be the SORTED, row-aligned training text (row `i` of this file is the
# sentence behind row `i` of the DB), not the raw `en.txt.gz` dump: the dump is
# neither sorted nor deduplicated, so IDs from the index would print unrelated
# sentences.
DEFAULT_TEXT_PATH = "OpenSubtitles_en_20M_sorted.txt"
DEFAULT_QUERY = "I am so in love with you."
DEFAULT_N_PROBE = 128


def _embed_query(text: str) -> np.ndarray:
    """Embed a sentence with the same model used to build the dataset."""
    from adb_project_generate_dataset import _detect_device, _load_model

    model = _load_model(_detect_device())
    vector = model.encode(text, convert_to_numpy=True)
    return np.asarray(vector, dtype=np.float32).reshape(DIMENSION)


def main(argv: list[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    db_path = args[0] if len(args) > 0 else DEFAULT_DB_PATH
    query_text = args[1] if len(args) > 1 else DEFAULT_QUERY
    text_path = args[2] if len(args) > 2 else DEFAULT_TEXT_PATH
    n_probe = int(args[3]) if len(args) > 3 else DEFAULT_N_PROBE

    if not os.path.exists(db_path):
        print(f"Error: Could not find raw database '{db_path}'")
        return 1

    if not os.path.exists(text_path):
        print(
            f"[Warning] Sentence text file '{text_path}' not found; the top-10 "
            "results will show IDs only. Pass the row-aligned sorted training "
            "text (e.g. OpenSubtitles_en_20M_sorted.txt) as the 3rd argument."
        )

    needs_build = not VecDB.index_exists(db_path)

    print("--- Initialization ---")
    t0 = time.time()
    db = VecDB(database_file_path=db_path, new_db=needs_build)
    build_time = time.time() - t0

    if needs_build:
        print(f"Build completed in {build_time:.2f} seconds.")
    else:
        print("Existing index files loaded instantly.")

    print("\n--- Testing Retrieval ---")
    print(f"Text Query : '{query_text}'")

    try:
        query = _embed_query(query_text)
    except (ImportError, ModuleNotFoundError, NameError, ValueError) as exc:
        print(f"[Warning] Could not embed the query ({exc}).")
        print("[Warning] Using a random 64D vector fallback.")
        query = np.random.default_rng(999).standard_normal(DIMENSION).astype(np.float32)

    # Reset the tracker right before the query so the build phase and model
    # loading are not counted.
    start_tracking()

    t1 = time.time()
    top_ids, bytes_read, dist_bytes = db.retrieve_one(query, skip=n_probe, top_k=10)
    retrieval_time = time.time() - t1
    actual_os_bytes = stop_tracking()

    cost = bytes_read + C_COST * dist_bytes / FLOAT32_VECTOR_BYTES

    sentences_map = fetch_sentences_by_ids(text_path, top_ids)

    print("\n--- Top 10 Sentences ---")
    for rank, row_id in enumerate(top_ids, 1):
        text = sentences_map.get(row_id, "[Text not found]")
        print(f"{rank}. [ID: {row_id}] {text}")

    print(f"\nLatency        : {retrieval_time:.4f} seconds")
    print(f"Reported bytes : {bytes_read:,}")
    print(f"Actual OS bytes: {actual_os_bytes:,}")

    if actual_os_bytes == bytes_read:
        print("AUDIT PASS: Reported bytes match OS requests exactly.")
    else:
        print("AUDIT FAIL: Mismatch between reported and actual read sizes.")
        return 1

    print(f"\ndist_bytes     : {dist_bytes:,}")
    print(f"Total Cost     : {cost:,.2f} units")
    return 0
