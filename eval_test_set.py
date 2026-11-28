import glob
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

from vec_db import VecDB

DIMENSION = 64


def get_peak_memory_kb() -> int:
    """Returns the peak memory usage of the current process in KB (Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def get_index_size_mb(db_path: str) -> float:
    """Sums the size of all generated index files for the given database."""
    index_dir = os.path.join("generated_index")
    pattern = os.path.join(index_dir, os.path.basename(db_path) + "*")
    total_bytes = sum(os.path.getsize(f) for f in glob.glob(pattern))
    return total_bytes / (1024 * 1024)


def _normalize_l2(x: np.ndarray) -> np.ndarray:
    """In-place row-wise L2 normalization (zero vectors remain zero)."""
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    np.divide(x, norms, out=x, where=norms > 0)
    return x


def batch_exact_chunked_search(
    db_path: str, query_matrix: np.ndarray, top_k: int = 10
) -> np.ndarray:
    file_size = os.path.getsize(db_path)
    total_rows = file_size // (DIMENSION * 4)
    db_mmap = np.memmap(
        db_path, dtype=np.float32, mode="r", shape=(total_rows, DIMENSION)
    )

    num_queries = query_matrix.shape[0]
    best_scores = np.full((num_queries, top_k), -np.inf, dtype=np.float32)
    best_ids = np.zeros((num_queries, top_k), dtype=np.int64)

    chunk_size = 250_000
    query_batch_size = 128

    for start in range(0, total_rows, chunk_size):
        end = min(start + chunk_size, total_rows)
        chunk = np.array(db_mmap[start:end], dtype=np.float32, copy=True)
        _normalize_l2(chunk)
        chunk_len = chunk.shape[0]
        k = min(top_k, chunk_len)

        for q_start in range(0, num_queries, query_batch_size):
            q_end = min(q_start + query_batch_size, num_queries)
            scores = query_matrix[q_start:q_end] @ chunk.T

            if k < chunk_len:
                local_ids = np.argpartition(scores, -k, axis=1)[:, -k:]
                top_scores = np.take_along_axis(scores, local_ids, axis=1)
            else:
                local_ids = np.broadcast_to(
                    np.arange(chunk_len, dtype=np.int64), (q_end - q_start, chunk_len)
                )
                top_scores = scores

            global_ids = local_ids.astype(np.int64) + start

            for i, q in enumerate(range(q_start, q_end)):
                combined_scores = np.concatenate((best_scores[q], top_scores[i]))
                combined_ids = np.concatenate((best_ids[q], global_ids[i]))

                order = np.lexsort((combined_ids, -combined_scores))[:top_k]
                best_scores[q] = combined_scores[order]
                best_ids[q] = combined_ids[order]

        del chunk

    return best_ids


def _exact_worker(db_path, norm_queries, cache_file):
    """Runs in a separate process so its memory spike doesn't pollute the main script."""
    exact_ids = batch_exact_chunked_search(db_path, norm_queries, top_k=10)
    np.save(cache_file, exact_ids)


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("Usage: python eval_test_set.py <db_dat_file> <test_dat_file> [n_probe]")
        sys.exit(1)

    db_path = sys.argv[1]
    test_path = sys.argv[2]
    n_probe = int(sys.argv[3]) if len(sys.argv) > 3 else 128

    if not os.path.exists(db_path) or not os.path.exists(test_path):
        print("Error: Could not find database or test file.")
        sys.exit(1)

    print(f"\n[1/4] Loading Test Set '{test_path}'...")
    test_size = os.path.getsize(test_path) // (DIMENSION * 4)
    raw_test_queries = np.memmap(
        test_path, dtype=np.float32, mode="r", shape=(test_size, DIMENSION)
    )

    norm_queries = _normalize_l2(
        np.array(raw_test_queries, dtype=np.float32, copy=True)
    )

    # Isolated Exact Ground Truth Run with Caching
    gt_cache_file = f"gt_cache_{os.path.basename(test_path)}.npy"
    if os.path.exists(gt_cache_file):
        print(f"\n[2/4] Loading cached Ground Truth from '{gt_cache_file}'...")
        exact_ids_matrix = np.load(gt_cache_file)
    else:
        print("\n[2/4] Running Exact Ground Truth in ISOLATED process...")
        t0 = time.time()
        p = mp.Process(
            target=_exact_worker, args=(db_path, norm_queries, gt_cache_file)
        )
        p.start()
        p.join()
        exact_ids_matrix = np.load(gt_cache_file)
        print(f"      Completed in {time.time() - t0:.2f} seconds. RAM is now clean.")

    print(f"\n[3/4] Loading VecDB ({db_path})...")
    db = VecDB(database_file_path=db_path, new_db=False)

    print(f"\n[4/4] Evaluating VecDB on {test_size} queries (n_probe={n_probe})...")
    total_recall = 0.0
    total_cost = 0.0
    total_latency = 0.0

    # The memory high-water mark will now strictly belong to VecDB
    for i in range(test_size):
        query = np.array(raw_test_queries[i], dtype=np.float32)

        t1 = time.time()
        pred_ids, bytes_read, dist_bytes = db.retrieve_one(
            query, skip=n_probe, top_k=10
        )
        latency = time.time() - t1

        cost = bytes_read + 100 * (dist_bytes / 256)

        exact_set = set(exact_ids_matrix[i].tolist())
        pred_set = set(pred_ids)
        recall = len(exact_set.intersection(pred_set)) / 10.0

        total_recall += recall
        total_cost += cost
        total_latency += latency

        if (i + 1) % 50 == 0:
            print(f"      Processed {i + 1}/{test_size} queries...")

    avg_recall = total_recall / test_size
    avg_cost = total_cost / test_size

    total_retrieval_time_ms = total_latency * 1000
    peak_memory_kb = get_peak_memory_kb()
    index_size_mb = get_index_size_mb(db_path)
    score_v = 10 * np.log10(avg_cost) if avg_cost > 0 else 0

    print(" FINAL EVALUATION REPORT")
    print("=" * 55)
    print(f" Total Queries        : {test_size}")
    print(f" Avg Recall@10        : {avg_recall:.4f} ({(avg_recall * 100):.1f}%)")
    print(f" Avg Cost             : {avg_cost:,.2f} units/query")
    print(f" Score (v)            : {score_v:.4f}  [10*log10(avg_cost)]")
    print("-" * 55)
    print(f" Total Retrieval Time : {total_retrieval_time_ms:,.2f} ms")
    print(f" Avg Retrieval Time : {total_retrieval_time_ms / test_size:,.2f} ms")
    print(
        f" Peak Memory          : {peak_memory_kb:,} KB",
        f" ({peak_memory_kb / 1024:,.2f} MB)",
    )
    print(f" Index Size on Disk   : {index_size_mb:,.2f} MB")
    print("=" * 55)
