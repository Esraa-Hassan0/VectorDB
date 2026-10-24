"""
vec_db.py  --  Reference brute-force implementation (Advanced Databases project)

This file shows the REQUIRED interface and the REQUIRED cost counting.
You replace the brute-force logic inside `retrieve_one` with your own index.

Two search functions
--------------------
retrieve_one(query, skip, top_k=10)     <-- YOU IMPLEMENT THIS
    Answers ONE query. Returns (result, bytes_read, dist_bytes).
    NO CACHE, anywhere:
      - nothing may be loaded at import time / at module level either,
      - nothing may be stored on self and reused across calls,
      - no global variables, no functools.lru_cache, no on-disk OS cache
        assumptions.
    Everything it needs, including small files such as centroids, must be
    read from disk inside this call, every time it is called. Be careful
    with anything you attach to `self` elsewhere in the class: if a later
    call to retrieve_one() can read it without going back to disk, it is
    a cache.

retrieve(queries, skip, top_k=10)       <-- PROVIDED, DO NOT CHANGE
    Loops over the queries, calls retrieve_one for each, and sums the counters.
    Because of this, costs are automatically counted PER QUERY.

The second parameter (`skip` here) is your TUNABLE parameter. You may give it
any name and any meaning, but it must stay the second parameter, and top_k=10
must stay the third.

Cost model (used for ranking):
    cost = bytes_read + C * dist_bytes / 256
    dist_bytes = distance_computations * bytes_per_vector_compared
where C = 100 and 256 = size in bytes of one float32 vector of dimension 64.
"""

import os
from typing import Annotated, List, Tuple

import numpy as np

DIMENSION = 64                                   # embedding size
FLOAT32_ELEMENT_SIZE = np.dtype(np.float32).itemsize     # 4 bytes
ROW_BYTES = DIMENSION * FLOAT32_ELEMENT_SIZE             # 256 bytes per stored vector

# Rows scored per chunk. Keeps peak RAM small (about 2 MB with the default)
# while avoiding one Python call per row.
CHUNK_ROWS = 2000


class VecDB:
    def __init__(self, database_file_path="saved_db.dat", index_file_path=None,
                 new_db=True) -> None:
        # Only simple values (strings, integers) may be stored here.
        # Do NOT read files or build arrays in __init__: that would be a cache.
        # index_file_path defaults to None because the evaluator does not pass
        # it: it only ever gives you database_file_path (the path to the raw
        # database it wants you to index). Decide your own index file name(s)
        # if index_file_path is None.
        self.db_path = database_file_path
        self.index_path = index_file_path
        if new_db:
            # a new database: build the index over the existing database file
            self._build_index()

    # ------------------------------------------------------------------
    # Provided utilities
    # ------------------------------------------------------------------
    def _get_num_records(self) -> int:
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: Annotated[np.ndarray, (int, DIMENSION)]):
        """Appends new rows to the database file and rebuilds the index.
        OPTIONAL: the evaluator does not call this. Support it only if you
        want to; it is not required for the project."""
        num_old_records = self._get_num_records()
        num_new_records = len(rows)
        full_shape = (num_old_records + num_new_records, DIMENSION)
        mmap_vectors = np.memmap(self.db_path, dtype=np.float32, mode="r+", shape=full_shape)
        mmap_vectors[num_old_records:] = rows
        mmap_vectors.flush()
        # Insertions are optional. Rebuild the index (or update it incrementally).
        self._build_index()

    def get_one_row(self, row_num: int) -> np.ndarray:
        """Reads ONE row from disk without loading the whole file."""
        offset = row_num * ROW_BYTES
        mmap_vector = np.memmap(self.db_path, dtype=np.float32, mode="r",
                                shape=(1, DIMENSION), offset=offset)
        return np.array(mmap_vector[0])

    def get_all_rows(self) -> np.ndarray:
        """Loads the ENTIRE database into memory at once.

        DANGER: on the 20M-row database this is ~5.12 GB, which by itself
        blows the 200 MB retrieval memory limit many times over. Do not
        call this from _build_index() in a way that keeps the result
        alive into retrieve_one() (that would also be a cache), and never
        call it from retrieve_one() at all. It exists only as a debugging
        / offline-inspection convenience.
        """
        num_records = self._get_num_records()
        vectors = np.memmap(self.db_path, dtype=np.float32, mode="r",
                            shape=(num_records, DIMENSION))
        return np.array(vectors)

    def _build_index(self):
        # Brute force needs no index. Your index building logic goes here:
        # it may read the database and write index files, but must not keep
        # anything in memory for later queries.
        pass

    # ------------------------------------------------------------------
    # Instrumented read: the ONLY place the brute force touches the file.
    # Every byte read from the database file is counted from here.
    # ------------------------------------------------------------------
    def _read_rows(self, start_row: int, n_rows: int, step: int = 1) -> Tuple[np.ndarray, int]:
        """
        Reads `n_rows` rows starting at `start_row`, keeping every `step`-th row
        (step=1 -> contiguous read). Returns (rows, bytes_read).

        For step > 1 only the rows that are kept are counted as read; this
        models a system that seeks directly to each kept row.
        """
        mm = np.memmap(self.db_path, dtype=np.float32, mode="r",
                       offset=start_row * ROW_BYTES, shape=(n_rows, DIMENSION))
        rows = np.array(mm[::step])          # copies only the kept rows into RAM
        del mm
        return rows, rows.shape[0] * ROW_BYTES

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------
    def retrieve_one(self, query: Annotated[np.ndarray, (DIMENSION,)],
                     skip: int, top_k: int = 10) -> Tuple[List[int], int, int]:
        """
        Brute-force top-k cosine-similarity search for ONE query.
        NO CACHE: nothing is stored on `self` or globally; the file is read
        from disk on every call.

        Parameters
        ----------
        query : one vector, shape (DIMENSION,) or (1, DIMENSION)
        skip  : the TUNABLE parameter of this reference solution (2nd parameter)
                    skip = 0 -> read every row of the database
                    skip = 1 -> read one row, skip one     (every 2nd row)
                    skip = s -> read one row, skip s rows  (every (s+1)-th row)
                Larger skip = fewer candidates = cheaper but lower recall.
                In your own index this can be anything (e.g. clusters to probe).
        top_k : number of neighbours to return (3rd parameter, default 10)

        Returns
        -------
        result     : list of the top_k row ids, best first
                     (row number is the vector ID; ties -> lowest ID)
        bytes_read : bytes read from the database/index files for this query
        dist_bytes : distance_computations * bytes_per_vector_compared
                     for this query
        """
        query = np.asarray(query, dtype=np.float32)
        if query.size != DIMENSION:
            raise ValueError(f"retrieve_one takes ONE query of {DIMENSION} values; "
                             f"got shape {query.shape}")

        # Scores are computed in float64 for precision consistency.
        q = query.reshape(-1).astype(np.float64)

        step = skip + 1
        num_records = self._get_num_records()

        best_scores = np.full(top_k, -np.inf, dtype=np.float64)
        best_ids = np.full(top_k, -1, dtype=np.int64)
        bytes_read = 0
        distance_computations = 0

        for chunk_start in range(0, num_records, CHUNK_ROWS * step):
            n_rows = min(CHUNK_ROWS * step, num_records - chunk_start)
            rows, nb = self._read_rows(chunk_start, n_rows, step)
            bytes_read += nb

            ids = chunk_start + np.arange(0, n_rows, step, dtype=np.int64)
            rows64 = rows.astype(np.float64)

            # dot product
            scores = (rows64 @ q)
            distance_computations += rows.shape[0]

            # merge this chunk with the running top-k; lowest ID wins ties
            all_scores = np.concatenate([best_scores, scores])
            all_ids = np.concatenate([best_ids, ids])
            order = np.lexsort((all_ids, -all_scores))[:top_k]
            best_scores = all_scores[order]
            best_ids = all_ids[order]

        # Brute force compares full float32 vectors (256 bytes each).
        bytes_per_vector_compared = ROW_BYTES
        dist_bytes = distance_computations * bytes_per_vector_compared

        # drop the -1 placeholders (only present if fewer than top_k rows were read)
        result = [int(i) for i in best_ids if i >= 0]
        return result, int(bytes_read), int(dist_bytes)

    def retrieve(self, queries: Annotated[np.ndarray, (int, DIMENSION)],
                 skip: int, top_k: int = 10) -> Tuple[List[List[int]], int, int]:
        """
        PROVIDED -- DO NOT CHANGE.
        Calls retrieve_one for every query and sums the counters, so costs are
        counted per query.

        Returns
        -------
        results    : list with one list of top_k row ids per query
        bytes_read : sum of bytes_read over all queries
        dist_bytes : sum of dist_bytes over all queries
        """
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes

    # ------------------------------------------------------------------
    # Similarity measure (provided; kept for reference / checking)
    # ------------------------------------------------------------------
    def _cal_score(self, vec1, vec2):
        dot_product = np.dot(vec1, vec2)
        norm_vec1 = np.linalg.norm(vec1)
        norm_vec2 = np.linalg.norm(vec2)
        return dot_product / (norm_vec1 * norm_vec2)


# ----------------------------------------------------------------------
# Cost and recall helpers (use them to check your own numbers)
# ----------------------------------------------------------------------
C = 100                     # exchange rate between computation and bytes
FLOAT32_VECTOR_BYTES = 256  # 64 * 4


def total_cost(bytes_read: int, dist_bytes: int) -> float:
    """cost = bytes_read + C * dist_bytes / 256"""
    return bytes_read + C * dist_bytes / FLOAT32_VECTOR_BYTES


def recall_at_k(results: List[List[int]], truth: List[List[int]]) -> float:
    """Mean fraction of the true top-k found, averaged over queries."""
    hits = [len(set(r) & set(t)) / len(t) for r, t in zip(results, truth)]
    return float(np.mean(hits))


if __name__ == "__main__":
    # Small, self-contained self-test: writes a RANDOM 10,000-row database to
    # a temp file, runs the brute-force reference over it, and cleans up.
    # This only exercises the interface and counting shown above -- it says
    # nothing about your own index's recall/cost on the real data.
    #
    # To try this against the real project data instead, point
    # database_file_path at the 20M-row embedding file you were given (see
    # the dataset-generation scripts), e.g.:
    #     db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)
    import time

    demo_path = "demo_db.dat"
    rng = np.random.default_rng(123)
    demo_rows = rng.random((10_000, DIMENSION)).astype(np.float32)
    mm = np.memmap(demo_path, dtype=np.float32, mode="w+", shape=demo_rows.shape)
    mm[:] = demo_rows[:]
    mm.flush()
    del mm

    db = VecDB(database_file_path=demo_path, new_db=False)
    rng = np.random.default_rng(456)
    Q = rng.random((20, DIMENSION)).astype(np.float32)

    truth, b0, d0 = db.retrieve(Q, 0, 10)
    print(f"skip=0  bytes_read={b0:,}  dist_bytes={d0:,}  cost={total_cost(b0, d0):,.0f}")
    for s in (1, 3, 7, 15):
        t0 = time.time()
        res, b, d = db.retrieve(Q, s, 10)
        print(f"skip={s:<2d} recall={recall_at_k(res, truth):.3f}  bytes_read={b:,}  "
              f"dist_bytes={d:,}  cost={total_cost(b, d):,.0f}  10log(cost)={10 * np.log10(total_cost(b, d)):,.0f}  ({time.time()-t0:.2f}s)")
    os.remove(demo_path)
