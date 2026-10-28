"""Row-ID -> sentence lookup for the demo CLI."""

import os


def fetch_sentences_by_ids(text_file_path: str, row_ids: list) -> dict:
    """
    Fetches the actual text for the given row IDs (0-indexed) in a single
    memory-safe pass. Returns a dictionary mapping {row_id: "sentence string"}.
    """
    if not os.path.exists(text_file_path):
        return {r: f"[Error: {text_file_path} not found]" for r in row_ids}

    target_ids = set(row_ids)
    results = {}

    # Track the highest ID so we can break early instead of reading the whole
    # 20M-line file.
    max_target = max(target_ids) if target_ids else -1

    with open(text_file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in target_ids:
                results[i] = line.strip()

            # Stop reading once we pass the highest required ID.
            if i >= max_target:
                break

    return results
