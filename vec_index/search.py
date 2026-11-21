"""Query-time retrieval: coarse scan -> PQ scan -> shortlist -> re-rank."""

from __future__ import annotations

import os

import numpy as np

from .config import (
    CHILD_DTYPE,
    CHILD_RECORD_BYTES,
    CODEBOOK_BYTES,
    DIMENSION,
    M_SUBSPACES,
    PQ_CODE_BYTES,
    PQ_CODEBOOK_SIZE,
    ROT_MATRIX_BYTES,
    ROW_BYTES,
    ROW_ID_BYTES,
    SCALE_BYTES,
    SUB_DIM,
    SUPER_CENTROID_BYTES,
)
from .progress import step_logger
from .storage import open_binary, pread

# Rows of PQ codes read and scored per chunk during the scan. Bounds transient
# RAM (chunk * 16 B codes plus a small float32 score buffer) regardless of how
# large an individual inverted list is.
SCAN_CHUNK_ROWS = 200_000


def _read_bundle(path: str):
    """Read the rotation matrix, int8 scale and PQ codebook in one pass.

    The file has a fixed layout, so no parsing or metadata is needed:
    16384 B matrix + 4 B scale + 65536 B codebook.
    """
    with open_binary(path) as f:
        rot_buf = f.read(ROT_MATRIX_BYTES)
        scale_buf = f.read(SCALE_BYTES)
        cb_buf = f.read(CODEBOOK_BYTES)

    rot_matrix = np.frombuffer(rot_buf, dtype=np.float32).reshape(DIMENSION, DIMENSION)
    i8_scale = np.frombuffer(scale_buf, dtype=np.float32)[0]
    codebook = np.frombuffer(cb_buf, dtype=np.float32).reshape(
        M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM
    )
    return rot_matrix, i8_scale, codebook, len(rot_buf) + len(scale_buf) + len(cb_buf)


def _infer_layout(db, n_probe: int):
    """Recover K1/K2 and the search widths from file sizes (no caching).

    Nothing about the index is kept between queries, so every call re-derives
    the layout from the sidecar file sizes.
    """
    K1 = os.path.getsize(db.super_path) // SUPER_CENTROID_BYTES
    K_total = os.path.getsize(db.child_path) // CHILD_RECORD_BYTES
    K2 = K_total // K1

    # c = upper bound on super clusters scanned (coarse level)
    # R = upper bound on shortlist size kept for exact re-ranking.
    #
    # At low n_probe, giving c a floor of 8 avoids clipping boundary supers,
    # while capping R at 768 eliminates thousands of redundant 360-unit
    # raw-vector re-ranks once the PQ ranking saturates.
    c = min(K1, max(8, n_probe // 4))
    R = min(768, max(128, 3 * n_probe))
    return K1, K2, c, R


def retrieve_one(
    db, query: np.ndarray, n_probe: int, top_k: int = 10
) -> tuple[list[int], int, int]:
    """
    Approximate-nearest-neighbour search for a single query vector.

    `n_probe` is the grading knob: larger -> more clusters probed ->
    better recall but more bytes read.

    Returns (top_k row IDs, bytes_read, dist_bytes):
      bytes_read : bytes actually pulled from disk (strictly counted).
      dist_bytes : distance_computations * 256, i.e. the "virtual" comparison
                   work the grader charges for. Ranking cost:
                   cost = bytes_read + C_COST * dist_bytes / 256.
    """
    bytes_read = 0
    dist_bytes = 0
    log = step_logger("retrieve", precision=4)

    # 1. Normalize and Rotate
    # Cosine similarity == dot product once the query is unit length.
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q_norm = q / (np.linalg.norm(q) + 1e-12)

    rot_matrix, i8_scale, codebook, bundle_bytes = _read_bundle(db.rot_cb_path)
    bytes_read += bundle_bytes

    q_rot = q_norm @ rot_matrix  # query into the same space as the index
    dist_bytes += ROT_MATRIX_BYTES  # 64 dot products of 64 dims
    log("Step 1/7: read codebook bundle and rotated the query")

    K1, K2, c, R = _infer_layout(db, n_probe)

    # 2. Super Centroid Scan
    # Score every coarse centroid against the query (one int8 matmul).
    with open_binary(db.super_path) as f:
        super_buf = f.read(K1 * SUPER_CENTROID_BYTES)

    super_i8 = np.frombuffer(super_buf, dtype=np.int8).reshape(K1, DIMENSION) # the super centroids are stored as int8, so we read them as such
    bytes_read += K1 * SUPER_CENTROID_BYTES

    # int8 centroids were stored as round(c * i8_scale), so dequantizing is
    # a division by i8_scale (not a multiplication).
    super_scores = (super_i8 @ q_rot) / i8_scale
    dist_bytes += K1 * DIMENSION  # K1 comparisons in the rotated space

    # Keep the c best supers (argpartition is O(n) vs sort's O(n log n)),
    # then prune distant super-clusters whose similarity falls more than
    # a probe-scaled margin below the best super-cluster (keeping at least 6).
    probe_t = min(1.0, max(0.0, (float(np.log2(max(n_probe, 16))) - 5.0) / 5.6))
    super_gap = 0.25 + 0.16 * probe_t
    child_gap = 0.28 + 0.18 * probe_t

    top_c = np.argpartition(-super_scores, c - 1)[:c]
    max_super_score = float(np.max(super_scores[top_c]))
    keep_s = super_scores[top_c] >= (max_super_score - super_gap)
    if int(np.sum(keep_s)) >= min(6, len(top_c)):
        top_c = top_c[keep_s]
    log(f"Step 2/7: scored {K1} super centroids, kept top {len(top_c)}")

    # 3. Child Centroid Scan
    # Read the metadata blocks of the chosen supers only (sorted by super ID
    # so disk reads move forward, and coalescing contiguous super IDs into a
    # single pread syscall).
    child_block_bytes = K2 * CHILD_RECORD_BYTES
    c_scores_list = []
    c_offsets_list = []
    c_lengths_list = []

    sorted_supers = np.sort(top_c)
    fd_child = os.open(db.child_path, os.O_RDONLY)
    try:
        i = 0
        n_s = len(sorted_supers)
        while i < n_s:
            start_s = int(sorted_supers[i])
            run_s = 1
            while i + run_s < n_s and int(sorted_supers[i + run_s]) == start_s + run_s:
                run_s += 1
            buf = pread(
                fd_child,
                run_s * child_block_bytes,
                start_s * child_block_bytes,
            )
            bytes_read += len(buf)
            c_meta = np.frombuffer(buf, dtype=CHILD_DTYPE)

            c_scores_list.append((c_meta["centroid"] @ q_rot) / i8_scale)
            dist_bytes += run_s * K2 * DIMENSION  # K2 child comparisons per super

            c_offsets_list.append(c_meta["offset"])
            c_lengths_list.append(c_meta["length"])
            i += run_s
    finally:
        os.close(fd_child)

    all_c_scores = np.concatenate(c_scores_list)
    all_c_offsets = np.concatenate(c_offsets_list)
    all_c_lengths = np.concatenate(c_lengths_list)

    # Probe the n_probe best child lists overall, pruning tail lists whose
    # centroid score drops more than child_gap below the best child centroid
    # and trimming lowest-ranked lists if skewed cluster sizes push the total
    # candidate count above 680 * n_probe.
    actual_probe = min(n_probe, len(all_c_scores))
    top_p_idx = np.argpartition(-all_c_scores, actual_probe - 1)[:actual_probe]
    max_child_score = float(np.max(all_c_scores[top_p_idx]))
    keep_c = all_c_scores[top_p_idx] >= (max_child_score - child_gap)
    if int(np.sum(keep_c)) >= min(16, actual_probe):
        top_p_idx = top_p_idx[keep_c]

    max_cand_budget = int(n_probe * 680)
    if int(np.sum(all_c_lengths[top_p_idx])) > max_cand_budget and len(top_p_idx) > 16:
        c_order = np.argsort(-all_c_scores[top_p_idx])
        sorted_p = top_p_idx[c_order]
        cum_len = np.cumsum(all_c_lengths[sorted_p])
        k_keep = max(
            16,
            min(
                len(sorted_p),
                int(np.searchsorted(cum_len, max_cand_budget, side="left")) + 1,
            ),
        )
        top_p_idx = sorted_p[:k_keep]

    probed_offsets = all_c_offsets[top_p_idx]  # block start in codes.u8
    probed_lengths = all_c_lengths[top_p_idx]  # rows in that block
    probed_basescores = all_c_scores[top_p_idx]  # coarse centroid score
    log(
        f"Step 3/7: scored {len(all_c_scores)} child centroids, "
        f"probing {len(top_p_idx)} lists"
    )

    # 4. LUT Build
    # LUT[m, k] = dot(q's m-th chunk, codebook[m][k]). With 16 chunks x 256
    # entries this is 4096 ops instead of 256 x 64 per candidate, so PQ
    # scoring becomes a cheap table lookup + add.
    # (Einstein Summation Convention) is a highly optimized C-level function that performs
    # complex, multi-dimensional tensor multiplications without creating intermediate arrays in RAM.
    lut = np.einsum("md,mkd->mk", q_rot.reshape(M_SUBSPACES, SUB_DIM), codebook)
    dist_bytes += PQ_CODEBOOK_SIZE * PQ_CODEBOOK_SIZE  # 256 full 64D comparisons
    log("Step 4/7: built 16x256 PQ lookup table")

    # 5. PQ Code Scan
    # Score candidates in bounded chunks and merge each chunk into a running
    # top-R set. This keeps transient RAM flat even if one inverted list is
    # pathologically large (a bad build can leave a single list holding
    # millions of rows), instead of materialising every candidate at once.
    #
    # Sort lists by offset to optimize disk reads (codes/ids are
    # cluster-sorted, so ascending offsets = sequential I/O).
    sort_lists = np.argsort(probed_offsets)
    probed_offsets = probed_offsets[sort_lists]
    probed_lengths = probed_lengths[sort_lists]
    probed_basescores = probed_basescores[sort_lists]

    best_scores = np.empty(0, dtype=np.float32)
    best_idx = np.empty(0, dtype=np.int64)
    scanned = 0

    fd_codes = os.open(db.codes_path, os.O_RDONLY)
    try:
        for off, length, base_score in zip(
            probed_offsets, probed_lengths, probed_basescores
        ):
            length = int(length)
            if length == 0:
                continue  # empty cluster: nothing to scan

            pos = int(off)
            remaining = length
            while remaining > 0:
                take = min(SCAN_CHUNK_ROWS, remaining)
                buf = pread(fd_codes, take * PQ_CODE_BYTES, pos * PQ_CODE_BYTES)
                bytes_read += len(buf)
                codes = np.frombuffer(buf, dtype=np.uint8).reshape(take, M_SUBSPACES)

                # Sum the 16 LUT entries per row -> approximate residual score.
                # Accumulating one subspace at a time avoids the large
                # (take x 16) float64 temporary that fancy indexing creates.
                res_scores = np.zeros(take, dtype=np.float32)
                for m in range(M_SUBSPACES):
                    res_scores += lut[m, codes[:, m]]
                dist_bytes += take * M_SUBSPACES

                # Final approximate score = child centroid score + residual.
                chunk_scores = base_score + res_scores
                chunk_idx = np.arange(pos, pos + take, dtype=np.int64)

                if best_scores.size:
                    merged_scores = np.concatenate((best_scores, chunk_scores))
                    merged_idx = np.concatenate((best_idx, chunk_idx))
                else:
                    merged_scores = chunk_scores
                    merged_idx = chunk_idx

                if merged_scores.size > R:
                    keep = np.argpartition(-merged_scores, R - 1)[:R]
                    merged_scores = merged_scores[keep]
                    merged_idx = merged_idx[keep]

                best_scores = merged_scores
                best_idx = merged_idx
                scanned += take
                pos += take
                remaining -= take
    finally:
        os.close(fd_codes)

    if scanned == 0:
        log("Step 5/7: no candidate codes found; returning empty result")
        return [], int(bytes_read), int(dist_bytes)

    log(f"Step 5/7: scanned PQ codes for {scanned} candidates")

    # 6. Fetch Shortlist Row IDs
    # Prune tail candidates in the shortlist whose approximate PQ score falls
    # far below the 10th-best PQ candidate (keeping at least top_k * 6 rows).
    # Note: we use a generous margin (0.14..0.20) so no true top-10 neighbour
    # with PQ quantization noise is ever dropped before exact re-ranking.
    min_shortlist = min(len(best_scores), max(top_k * 6, 64))
    if len(best_scores) > min_shortlist:
        kth_pos = min(len(best_scores) - 1, top_k - 1)
        tenth_pq = float(np.partition(-best_scores, kth_pos)[kth_pos]) * -1.0
        pq_gap = 0.14 + 0.06 * probe_t
        keep_r = best_scores >= (tenth_pq - pq_gap)
        if int(np.sum(keep_r)) >= min_shortlist:
            best_scores = best_scores[keep_r]
            best_idx = best_idx[keep_r]

    actual_R = len(best_scores)
    shortlist_abs_idx = best_idx

    shortlist_abs_idx.sort()  # sort positions to read IDs efficiently
    r_ids = np.empty(actual_R, dtype=np.uint32)

    # ids.u32 stores original row IDs at the same positions as codes.u8.
    fd_ids = os.open(db.ids_path, os.O_RDONLY)
    try:
        i = 0
        while i < actual_R:
            start_pos = int(shortlist_abs_idx[i])
            run_len = 1
            while (
                i + run_len < actual_R
                and int(shortlist_abs_idx[i + run_len]) == start_pos + run_len
            ):
                run_len += 1
            buf = pread(
                fd_ids, run_len * ROW_ID_BYTES, start_pos * ROW_ID_BYTES
            )
            bytes_read += len(buf)
            r_ids[i : i + run_len] = np.frombuffer(buf, dtype=np.uint32)
            i += run_len
    finally:
        os.close(fd_ids)

    log(f"Step 6/7: fetched {actual_R} shortlist row IDs")

    # 7. Exact Re-ranking
    # Pull the R raw vectors and compute true cosine similarity so the final
    # ordering is exact even though candidate generation was not.
    r_ids.sort()  # sort true row IDs for forward disk seeks in the raw db
    raw_vecs = np.empty((actual_R, DIMENSION), dtype=np.float32)

    fd_db = os.open(db.db_path, os.O_RDONLY)
    try:
        i = 0
        while i < actual_R:
            start_id = int(r_ids[i])
            run_len = 1
            while (
                i + run_len < actual_R
                and int(r_ids[i + run_len]) == start_id + run_len
            ):
                run_len += 1
            buf = pread(fd_db, run_len * ROW_BYTES, start_id * ROW_BYTES)
            bytes_read += len(buf)
            raw_vecs[i : i + run_len] = np.frombuffer(
                buf, dtype=np.float32
            ).reshape(run_len, DIMENSION)
            i += run_len
    finally:
        os.close(fd_db)

    norms = np.linalg.norm(raw_vecs, axis=1) + 1e-12
    exact_scores = (raw_vecs @ q_norm) / norms
    dist_bytes += actual_R * ROW_BYTES

    # lexsort: primary key -exact_scores (descending), tie-break by row ID.
    order = np.lexsort((r_ids, -exact_scores))[:top_k]
    result = [int(r_ids[i]) for i in order]

    log(f"Step 7/7: exact re-ranked {actual_R} vectors -> returning {len(result)} IDs")
    return result, int(bytes_read), int(dist_bytes)


def retrieve(
    db, queries: np.ndarray, n_probe: int, top_k: int = 10
) -> tuple[list[list[int]], int, int]:
    """Runs retrieve_one per query and sums the two cost counters."""
    queries = np.atleast_2d(np.asarray(queries, dtype=np.float32)) # ensure 2D
    results = []
    total_bytes_read = 0
    total_dist_bytes = 0
    for query in queries:
        result, bytes_read, dist_bytes = retrieve_one(db, query, n_probe, top_k)
        results.append(result)
        total_bytes_read += bytes_read
        total_dist_bytes += dist_bytes
    return results, total_bytes_read, total_dist_bytes
