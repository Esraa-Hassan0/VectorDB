import gc
import os
import sys
import time

import numpy as np

from vec_db import VecDB

DIMENSION = 64


def embed_query_string(query_text: str) -> np.ndarray:
    """Embeds a text string into a 64D float32 vector using potion-base-2M."""
    try:
        from adb_project_generate_dataset import _detect_device, _load_model

        device = _detect_device()
        model = _load_model(device)
        vec = model.encode([query_text], convert_to_numpy=True)[0]
    except ImportError:
        print("[Warning] Could not import the embedding model.")
        print("[Warning] Using a random 64D vector fallback.")

    return np.asarray(vec, dtype=np.float32).reshape(DIMENSION)


def fetch_sentences_by_ids(text_file_path: str, row_ids: list) -> dict:
    """Reads the text file in a single pass and extracts the requested row IDs."""
    if not os.path.exists(text_file_path):
        return {}
    target_ids = set(row_ids)
    results = {}
    max_target = max(target_ids) if target_ids else -1

    with open(text_file_path, "r", encoding="utf-8", errors="replace") as f:
        for i, line in enumerate(f):
            if i in target_ids:
                results[i] = line.strip()
            if i >= max_target:
                break
    return results


def _normalize_l2(x: np.ndarray) -> np.ndarray:
    """In-place row-wise L2 normalization (zero vectors remain zero)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.divide(x, norms, out=x, where=norms > 0)
    return x


def exact_chunked_search(
    db_path: str, query_vec: np.ndarray, top_k: int = 10
) -> tuple[list, list]:
    """
    Streams the 20M dataset in 250k-row chunks (~64 MB per chunk) using NumPy
    so RAM usage stays well below the OOM threshold.
    """
    file_size = os.path.getsize(db_path)
    total_rows = file_size // (DIMENSION * 4)
    db_mmap = np.memmap(
        db_path, dtype=np.float32, mode="r", shape=(total_rows, DIMENSION)
    )

    chunk_size = 250_000  # ~64 MB per chunk
    q = query_vec.reshape(DIMENSION)

    best_scores = np.full(top_k, -np.inf, dtype=np.float32)
    best_ids = np.zeros(top_k, dtype=np.int64)

    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)

        chunk = np.array(db_mmap[start:end], dtype=np.float32, copy=True)
        _normalize_l2(chunk)

        scores = chunk @ q
        k = min(top_k, scores.shape[0])
        if k < scores.shape[0]:
            local_ids = np.argpartition(scores, -k)[-k:]
        else:
            local_ids = np.arange(scores.shape[0], dtype=np.int64)

        top_scores = scores[local_ids]
        global_ids = local_ids.astype(np.int64) + start

        combined_scores = np.concatenate((best_scores, top_scores))
        combined_ids = np.concatenate((best_ids, global_ids))

        order = np.lexsort((combined_ids, -combined_scores))[:top_k]
        best_scores = combined_scores[order]
        best_ids = combined_ids[order]

        del chunk

    del db_mmap
    gc.collect()
    return [int(x) for x in best_ids], [float(s) for s in best_scores]


if __name__ == "__main__":
    # Usage: python eval_faiss.py [<query_text>] [n_probe] [db_path] [text_path]
    query_text = sys.argv[1] if len(sys.argv) > 1 else "Are you fluent in French?"
    n_probe = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    db_path = sys.argv[3] if len(sys.argv) > 3 else "OpenSubtitles_en_20M_emb_64.dat"

    if not os.path.exists(db_path):
        print(f"Error: Could not find '{db_path}'")
        sys.exit(1)

    print(f"[1/4] Embedding Query String: '{query_text}'...")
    raw_query = embed_query_string(query_text)

    # Prepare L2-normalized 2D query for Inner Product (= Cosine Similarity)
    norm_query = _normalize_l2(raw_query.reshape(1, DIMENSION).copy())

    print(f"\n[2/4] Loading VecDB ({db_path})...")
    db = VecDB(database_file_path=db_path, new_db=False)

    print("\n[3/4] Running Chunked Exact Search (Ground Truth)...")
    t1 = time.time()
    exact_top_10, exact_scores = exact_chunked_search(db_path, norm_query, top_k=10)
    exact_time = time.time() - t1
    print(f"      Exact IDs : {exact_top_10}")
    print(f"      Exact Time: {exact_time:.2f} sec")

    print(f"\n[4/4] Running Custom VecDB Search (n_probe={n_probe})...")
    t2 = time.time()
    pred_top_10, bytes_read, dist_bytes = db.retrieve_one(
        raw_query, skip=n_probe, top_k=10
    )
    pred_time = time.time() - t2
    print(f"      Custom IDs  : {pred_top_10}")
    print(f"      Custom Time : {pred_time:.4f} sec")


    intersection = set(exact_top_10).intersection(set(pred_top_10))
    recall = len(intersection) / 10.0
    cost = bytes_read + 100 * (dist_bytes / 256)

    score = 10.0 * np.log10(max(cost, 1e-12))

    print("\n" + "=" * 55)
    print(" EVALUATION RESULTS")
    print("=" * 55)
    print(f" Query      : '{query_text}'")
    print(f" Recall@10  : {recall:.2f} ({len(intersection)}/10 exact matches)")
    print(f" Custom Speed : {pred_time:.4f} sec (vs Exact {exact_time:.2f} sec)")
    print(f" Total Cost : {cost:,.2f} units")
    print(f" Score (v)  : {score:.4f}  [10*log10(cost)]")
    print("=" * 55)
