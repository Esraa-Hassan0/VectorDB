import gc
import os
import sys
import time

import faiss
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


def faiss_chunked_search(
    db_path: str, query_vec: np.ndarray, top_k: int = 10
) -> tuple[list, list]:
    """
    Streams the 20M dataset in 250k-row chunks (~64 MB per chunk) through Faiss
    so RAM usage stays well below the OOM threshold.
    """
    file_size = os.path.getsize(db_path)
    total_rows = file_size // (DIMENSION * 4)
    db_mmap = np.memmap(
        db_path, dtype=np.float32, mode="r", shape=(total_rows, DIMENSION)
    )

    chunk_size = 250_000  # ~64 MB per chunk

    best_scores = np.full(top_k, -np.inf, dtype=np.float32)
    best_ids = np.zeros(top_k, dtype=np.int64)

    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)

        chunk = np.array(db_mmap[start:end], dtype=np.float32, copy=True)
        faiss.normalize_L2(chunk)

        index = faiss.IndexFlatIP(DIMENSION)
        index.add(chunk)
        scores, local_ids = index.search(query_vec, top_k)

        global_ids = local_ids[0] + start

        combined_scores = np.concatenate((best_scores, scores[0]))
        combined_ids = np.concatenate((best_ids, global_ids))

        order = np.lexsort((combined_ids, -combined_scores))[:top_k]
        best_scores = combined_scores[order]
        best_ids = combined_ids[order]

        del index
        del chunk

    del db_mmap
    gc.collect()
    return [int(x) for x in best_ids], [float(s) for s in best_scores]


if __name__ == "__main__":
    # Usage: python eval_faiss.py [<query_text>] [n_probe] [db_path] [text_path]
    query_text = sys.argv[1] if len(sys.argv) > 1 else "I am so in love with you."
    n_probe = int(sys.argv[2]) if len(sys.argv) > 2 else 128
    db_path = sys.argv[3] if len(sys.argv) > 3 else "OpenSubtitles_en_20M_emb_64.dat"
    text_path = sys.argv[4] if len(sys.argv) > 4 else "OpenSubtitles_en_20M_sorted.txt"

    if not os.path.exists(db_path):
        print(f"Error: Could not find '{db_path}'")
        sys.exit(1)

    print(f"[1/4] Embedding Query String: '{query_text}'...")
    raw_query = embed_query_string(query_text)

    # Prepare L2-normalized 2D query for Faiss Inner Product (= Cosine Similarity)
    faiss_query = raw_query.reshape(1, DIMENSION).copy()
    faiss.normalize_L2(faiss_query)

    print(f"\n[2/4] Loading VecDB ({db_path})...")
    db = VecDB(database_file_path=db_path, new_db=False)

    print("\n[3/4] Running Chunked Faiss Exact Search (Ground Truth)...")
    t1 = time.time()
    exact_top_10, exact_scores = faiss_chunked_search(db_path, faiss_query, top_k=10)
    faiss_time = time.time() - t1
    print(f"      Faiss IDs : {exact_top_10}")
    print(f"      Faiss Time: {faiss_time:.2f} sec")

    print(f"\n[4/4] Running Custom VecDB Search (n_probe={n_probe})...")
    t2 = time.time()
    pred_top_10, bytes_read, dist_bytes = db.retrieve_one(
        raw_query, skip=n_probe, top_k=10
    )
    pred_time = time.time() - t2
    print(f"      Custom IDs  : {pred_top_10}")
    print(f"      Custom Time : {pred_time:.4f} sec")

    # Fetch sentences for both sets of IDs if the text file exists
    all_ids = list(set(exact_top_10) | set(pred_top_10))
    sentences = fetch_sentences_by_ids(text_path, all_ids)

    if sentences:
        print("\n--- Faiss Ground Truth Top 10 ---")
        for rank, (r_id, score) in enumerate(zip(exact_top_10, exact_scores), 1):
            print(
                f"{rank:>2}. [ID: {r_id:<8} | cos={score:.4f}] {sentences.get(r_id, '[Not found]')}"
            )

        print("\n--- Custom VecDB Top 10 ---")
        for rank, r_id in enumerate(pred_top_10, 1):
            match_tag = "✓" if r_id in exact_top_10 else "✗"
            print(
                f"{rank:>2}. [{match_tag}] [ID: {r_id:<8}] {sentences.get(r_id, '[Not found]')}"
            )

    intersection = set(exact_top_10).intersection(set(pred_top_10))
    recall = len(intersection) / 10.0
    cost = bytes_read + 100 * (dist_bytes / 256)

    # Grading scale: v = 10 * log10(cost).
    score = 10.0 * np.log10(max(cost, 1e-12))

    print("\n" + "=" * 55)
    print(" EVALUATION RESULTS")
    print("=" * 55)
    print(f" Query      : '{query_text}'")
    print(f" Recall@10  : {recall:.2f} ({len(intersection)}/10 exact matches)")
    print(f" Custom Speed : {pred_time:.4f} sec (vs Faiss {faiss_time:.2f} sec)")
    print(f" Total Cost : {cost:,.2f} units")
    print(f" Score (v)  : {score:.4f}  [10*log10(cost)]")
    print("=" * 55)
