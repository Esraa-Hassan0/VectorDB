"""Query-time retrieval: int4 child routing -> 2-stage additive PQ16x4 -> exact re-rank."""

from __future__ import annotations

import os

import numpy as np

from .config import (
    CHILD_CENTROID_BYTES,
    CHILD_META_BYTES,
    CHILD_META_DTYPE,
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

# Rows of 8-byte coarse PQ codes read and scored per chunk during Stage A.
SCAN_CHUNK_ROWS = 200_000


def _read_bundle(path: str):
    """Read float16 rotation, 4 scales, and coarse/fine int8 PQ16x4 codebooks.

    Fixed layout: 8192 B float16 rot + 16 B scales + 1024 B cb1 + 1024 B cb2
    = 10,256 B total.
    """
    with open_binary(path) as f:
        rot_buf = f.read(ROT_MATRIX_BYTES)
        scales_buf = f.read(4 * SCALE_BYTES)
        cb1_buf = f.read(CODEBOOK_BYTES)
        cb2_buf = f.read(CODEBOOK_BYTES)

    rot_matrix = (
        np.frombuffer(rot_buf, dtype=np.float16)
        .reshape(DIMENSION, DIMENSION)
        .astype(np.float32)
    )
    scales = np.frombuffer(scales_buf, dtype=np.float32)
    super_scale, child_scale, cb1_scale, cb2_scale = (
        scales[0],
        scales[1],
        scales[2],
        scales[3],
    )
    cb1_i8 = np.frombuffer(cb1_buf, dtype=np.int8).reshape(
        M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM
    )
    cb2_i8 = np.frombuffer(cb2_buf, dtype=np.int8).reshape(
        M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM
    )
    total_read = len(rot_buf) + len(scales_buf) + len(cb1_buf) + len(cb2_buf)
    return (
        rot_matrix,
        super_scale,
        child_scale,
        cb1_scale,
        cb2_scale,
        cb1_i8,
        cb2_i8,
        total_read,
    )


def _infer_layout(db, n_probe: int):
    """Recover K1/K2 and search widths from file sizes (zero caching)."""
    K1 = os.path.getsize(db.super_path) // SUPER_CENTROID_BYTES
    K_total = os.path.getsize(db.child_path) // CHILD_CENTROID_BYTES
    K2 = K_total // K1

    # c = max super clusters opened (sublinear scaling cuts child scan cost).
    # R_fine = final shortlist size for exact float32 re-ranking.
    c = min(K1, max(10, int(round(1.22 * (n_probe**0.72)))))
    R_fine = min(896, max(96, int(round(0.85 * n_probe))))
    return K1, K2, c, R_fine


def _score_packed_4bit(packed: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """Score (N, 8) nibble-packed PQ16x4 codes against a (16, 16) LUT."""
    scores = np.zeros(packed.shape[0], dtype=np.float32)
    for b_idx in range(PQ_CODE_BYTES):
        byte_col = packed[:, b_idx]
        m = b_idx * 2
        scores += lut[m, byte_col & 0x0F]
        scores += lut[m + 1, byte_col >> 4]
    return scores


def retrieve_one(
    db, query: np.ndarray, n_probe: int, top_k: int = 10
) -> tuple[list[int], int, int]:
    """
    Approximate-nearest-neighbour search for a single query vector.

    Pipeline (zero cache, exact byte + distance accounting):
      1. Normalize query & rotate via float16 matrix (10,256 B bundle).
      2. Score K1 int8 super centroids -> top c (with probe-scaled gap filter).
      3. Score K2 packed int4 residual child centroids (32 B/child) per super
         -> pick top n_probe -> fetch only those P x 8 B metadata entries.
      4. Build two tiny 16x16 LUTs (coarse + fine additive PQ16x4).
      5. Stage A: scan 8 B/row coarse PQ codes -> keep top R_coarse (~3-4%).
      6. Stage B: fetch 8 B/row fine additive PQ codes for R_coarse survivors
         -> refine scores to full 16 B precision -> keep top R_fine (<= 512).
      7. Stage C: fetch R_fine row IDs & raw float32 vectors -> exact top-k.
    """
    bytes_read = 0
    dist_bytes = 0
    log = step_logger("retrieve", precision=4)

    # 1. Normalize and Rotate
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q_norm = q / (np.linalg.norm(q) + 1e-12)

    (
        rot_matrix,
        super_scale,
        child_scale,
        cb1_scale,
        cb2_scale,
        cb1_i8,
        cb2_i8,
        bundle_bytes,
    ) = _read_bundle(db.rot_cb_path)
    bytes_read += bundle_bytes

    q_rot = q_norm @ rot_matrix
    dist_bytes += ROT_MATRIX_BYTES  # 64 dot products against float16 rot (8,192 B)
    # log("Step 1/7: read 10KB bundle and rotated query")

    K1, K2, c, R_fine = _infer_layout(db, n_probe)

    # 2. Super Centroid Scan (64 B int8 per super)
    with open_binary(db.super_path) as f:
        super_buf = f.read(K1 * SUPER_CENTROID_BYTES)

    super_i8 = np.frombuffer(super_buf, dtype=np.int8).reshape(K1, DIMENSION)
    bytes_read += len(super_buf)

    super_scores = (super_i8 @ q_rot) / super_scale
    dist_bytes += K1 * SUPER_CENTROID_BYTES

    probe_t = min(1.0, max(0.0, (float(np.log2(max(n_probe, 16))) - 5.0) / 5.6))
    super_gap = 0.28 + 0.22 * probe_t
    child_gap = 0.30 + 0.25 * probe_t

    top_c = np.argpartition(-super_scores, c - 1)[:c]
    if n_probe < 1400:
        max_super_score = float(np.max(super_scores[top_c]))
        keep_s = super_scores[top_c] >= (max_super_score - super_gap)
        if int(np.sum(keep_s)) >= min(8, len(top_c)):
            top_c = top_c[keep_s]
    # log(f"Step 2/7: scored {K1} super centroids, kept top {len(top_c)}")

    # 3. Child Centroid Scan (32 B packed int4 residuals per child)
    # Pre-split q_rot into even/odd indices for fast dot product against
    # low/high nibbles without allocating a full unpacked (c*K2, 64) float array.
    q_even = q_rot[0::2]  # (32,)
    q_odd = q_rot[1::2]  # (32,)
    q_bias = 7.0 * float(np.sum(q_rot))  # subtracts offset +7 from all 64 dims

    child_block_bytes = K2 * CHILD_CENTROID_BYTES
    c_scores_list = []
    c_ids_list = []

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
            packed_c = np.frombuffer(buf, dtype=np.uint8).reshape(
                run_s * K2, CHILD_CENTROID_BYTES
            )

            # Dot product of unpacked int4 residual [-7, +7] with q_rot:
            # ((lo - 7) @ q_even + (hi - 7) @ q_odd) / child_scale
            lo = (packed_c & 0x0F).astype(np.float32)
            hi = (packed_c >> 4).astype(np.float32)
            res_dots = ((lo @ q_even) + (hi @ q_odd) - q_bias) / child_scale
            dist_bytes += run_s * K2 * CHILD_CENTROID_BYTES  # 32 B int4 per child

            # Add parent super score for each child in this contiguous run
            parent_scores = np.repeat(super_scores[start_s : start_s + run_s], K2)
            c_scores_list.append(parent_scores + res_dots)
            c_ids_list.append(
                np.arange(start_s * K2, (start_s + run_s) * K2, dtype=np.int32)
            )
            i += run_s
    finally:
        os.close(fd_child)

    all_c_scores = np.concatenate(c_scores_list)
    all_c_ids = np.concatenate(c_ids_list)

    actual_probe = min(n_probe, len(all_c_scores))
    top_p_local = np.argpartition(-all_c_scores, actual_probe - 1)[:actual_probe]
    if n_probe < 1400:
        max_child_score = float(np.max(all_c_scores[top_p_local]))
        keep_c = all_c_scores[top_p_local] >= (max_child_score - child_gap)
        if int(np.sum(keep_c)) >= min(16, actual_probe):
            top_p_local = top_p_local[keep_c]

    probed_c_ids = all_c_ids[top_p_local]
    probed_basescores = all_c_scores[top_p_local]

    # Fetch (offset, length) ONLY for the P probed child lists (8 B each),
    # coalescing contiguous child IDs into single pread calls.
    sort_c = np.argsort(probed_c_ids)
    probed_c_ids = probed_c_ids[sort_c]
    probed_basescores = probed_basescores[sort_c]

    n_probed = len(probed_c_ids)
    probed_offsets = np.empty(n_probed, dtype=np.uint32)
    probed_lengths = np.empty(n_probed, dtype=np.uint32)

    fd_meta = os.open(db.child_meta_path, os.O_RDONLY)
    try:
        i = 0
        while i < n_probed:
            start_c = int(probed_c_ids[i])
            run_c = 1
            while (
                i + run_c < n_probed and int(probed_c_ids[i + run_c]) == start_c + run_c
            ):
                run_c += 1
            buf = pread(fd_meta, run_c * CHILD_META_BYTES, start_c * CHILD_META_BYTES)
            bytes_read += len(buf)
            meta = np.frombuffer(buf, dtype=CHILD_META_DTYPE)
            probed_offsets[i : i + run_c] = meta["offset"]
            probed_lengths[i : i + run_c] = meta["length"]
            i += run_c
    finally:
        os.close(fd_meta)

    # Soft candidate budget proportional to average list size (N / K_total)
    avg_list_rows = max(
        1, (os.path.getsize(db.codes_path) // PQ_CODE_BYTES) // (K1 * K2)
    )
    budget_mult = 1.15 if n_probe < 1400 else 1.25
    max_cand_budget = int(n_probe * avg_list_rows * budget_mult)
    if int(np.sum(probed_lengths)) > max_cand_budget and n_probed > 16:
        c_order = np.argsort(-probed_basescores)
        cum_len = np.cumsum(probed_lengths[c_order])
        k_keep = max(
            16,
            min(
                n_probed,
                int(np.searchsorted(cum_len, max_cand_budget, side="left")) + 1,
            ),
        )
        keep_idx = c_order[:k_keep]
        probed_offsets = probed_offsets[keep_idx]
        probed_lengths = probed_lengths[keep_idx]
        probed_basescores = probed_basescores[keep_idx]

    # log(
    #     f"Step 3/7: scored {len(all_c_scores)} int4 child centroids, "
    #     f"probing {len(probed_offsets)} lists"
    # )

    # 4. Build Stage A (coarse) and Stage B (fine) 16x16 LUTs
    q_sub = q_rot.reshape(M_SUBSPACES, SUB_DIM)
    lut_coarse = np.einsum("md,mkd->mk", q_sub, cb1_i8) / cb1_scale
    lut_fine = np.einsum("md,mkd->mk", q_sub, cb2_i8) / cb2_scale
    dist_bytes += 2 * CODEBOOK_BYTES  # 2 x 1,024 B = 2,048 B
    # log("Step 4/7: built coarse + fine 16x16 PQ lookup tables")

    # 5. Stage A: Coarse 8-Byte PQ16x4 Scan
    # Sort lists by offset for sequential disk I/O.
    sort_lists = np.argsort(probed_offsets)
    probed_offsets = probed_offsets[sort_lists]
    probed_lengths = probed_lengths[sort_lists]
    probed_basescores = probed_basescores[sort_lists]

    total_cands = int(np.sum(probed_lengths))
    if total_cands == 0:
        return [], int(bytes_read), int(dist_bytes)

    # Keep top 5.5-7.0% of candidates (bounded to [768, 55000]) for Stage B
    # refinement. Stage B costs only 11.125 units/vector, so passing a generous
    # funnel from Stage A recovers ~0.008-0.012 recall for <2% extra total cost.
    coarse_frac = 0.055 if n_probe < 1000 else 0.070
    R_coarse = min(
        total_cands, max(R_fine * 6, min(55_000, int(total_cands * coarse_frac)))
    )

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
                continue

            pos = int(off)
            remaining = length
            while remaining > 0:
                take = min(SCAN_CHUNK_ROWS, remaining)
                buf = pread(fd_codes, take * PQ_CODE_BYTES, pos * PQ_CODE_BYTES)
                bytes_read += len(buf)
                packed = np.frombuffer(buf, dtype=np.uint8).reshape(take, PQ_CODE_BYTES)

                res_scores = _score_packed_4bit(packed, lut_coarse)
                dist_bytes += take * PQ_CODE_BYTES  # 8 B/candidate

                chunk_scores = base_score + res_scores
                chunk_idx = np.arange(pos, pos + take, dtype=np.int64)

                if best_scores.size:
                    merged_scores = np.concatenate((best_scores, chunk_scores))
                    merged_idx = np.concatenate((best_idx, chunk_idx))
                else:
                    merged_scores = chunk_scores
                    merged_idx = chunk_idx

                if merged_scores.size > R_coarse:
                    keep = np.argpartition(-merged_scores, R_coarse - 1)[:R_coarse]
                    merged_scores = merged_scores[keep]
                    merged_idx = merged_idx[keep]

                best_scores = merged_scores
                best_idx = merged_idx
                scanned += take
                pos += take
                remaining -= take
    finally:
        os.close(fd_codes)

    # log(f"Step 5/7: Stage A scanned {scanned} 8B coarse codes -> kept {len(best_scores)}")

    # 6. Stage B: Fine 8-Byte Additive PQ16x4 Refinement
    # Sort Stage-A survivor positions for forward coalesced reads on codes_fine.u8.
    order_pos = np.argsort(best_idx)
    surv_idx = best_idx[order_pos]
    surv_scores = best_scores[order_pos].copy()
    n_surv = len(surv_idx)

    fine_packed = np.empty((n_surv, PQ_CODE_BYTES), dtype=np.uint8)
    fd_fine = os.open(db.codes_fine_path, os.O_RDONLY)
    try:
        i = 0
        while i < n_surv:
            start_pos = int(surv_idx[i])
            run_len = 1
            while (
                i + run_len < n_surv
                and int(surv_idx[i + run_len]) == start_pos + run_len
            ):
                run_len += 1
            buf = pread(fd_fine, run_len * PQ_CODE_BYTES, start_pos * PQ_CODE_BYTES)
            bytes_read += len(buf)
            fine_packed[i : i + run_len] = np.frombuffer(buf, dtype=np.uint8).reshape(
                run_len, PQ_CODE_BYTES
            )
            i += run_len
    finally:
        os.close(fd_fine)

    surv_scores += _score_packed_4bit(fine_packed, lut_fine)
    dist_bytes += n_surv * PQ_CODE_BYTES  # 8 B/survivor

    # Narrow Stage-B refined candidates to R_fine (<= 512)
    actual_R = min(R_fine, n_surv)
    if n_surv > actual_R:
        top_r = np.argpartition(-surv_scores, actual_R - 1)[:actual_R]
        surv_scores = surv_scores[top_r]
        surv_idx = surv_idx[top_r]

    # Adaptive shortlist pruning on refined 16-byte additive PQ scores
    min_shortlist = min(len(surv_scores), max(top_k * 8, 80))
    if n_probe < 1000 and len(surv_scores) > min_shortlist:
        kth_pos = min(len(surv_scores) - 1, top_k - 1)
        tenth_pq = float(np.partition(-surv_scores, kth_pos)[kth_pos]) * -1.0
        pq_gap = 0.16 + 0.08 * probe_t
        keep_r = surv_scores >= (tenth_pq - pq_gap)
        if int(np.sum(keep_r)) >= min_shortlist:
            surv_idx = surv_idx[keep_r]

    actual_R = len(surv_idx)
    surv_idx.sort()
    r_ids = np.empty(actual_R, dtype=np.uint32)

    fd_ids = os.open(db.ids_path, os.O_RDONLY)
    try:
        i = 0
        while i < actual_R:
            start_pos = int(surv_idx[i])
            run_len = 1
            while (
                i + run_len < actual_R
                and int(surv_idx[i + run_len]) == start_pos + run_len
            ):
                run_len += 1
            buf = pread(fd_ids, run_len * ROW_ID_BYTES, start_pos * ROW_ID_BYTES)
            bytes_read += len(buf)
            r_ids[i : i + run_len] = np.frombuffer(buf, dtype=np.uint32)
            i += run_len
    finally:
        os.close(fd_ids)

    # log(f"Step 6/7: Stage B refined {n_surv} -> fetched {actual_R} shortlist IDs")

    # 7. Stage C: Exact float32 Cosine Re-Ranking
    r_ids.sort()
    raw_vecs = np.empty((actual_R, DIMENSION), dtype=np.float32)

    fd_db = os.open(db.db_path, os.O_RDONLY)
    try:
        i = 0
        while i < actual_R:
            start_id = int(r_ids[i])
            run_len = 1
            while (
                i + run_len < actual_R and int(r_ids[i + run_len]) == start_id + run_len
            ):
                run_len += 1
            buf = pread(fd_db, run_len * ROW_BYTES, start_id * ROW_BYTES)
            bytes_read += len(buf)
            raw_vecs[i : i + run_len] = np.frombuffer(buf, dtype=np.float32).reshape(
                run_len, DIMENSION
            )
            i += run_len
    finally:
        os.close(fd_db)

    norms = np.linalg.norm(raw_vecs, axis=1) + 1e-12
    exact_scores = (raw_vecs @ q_norm) / norms
    dist_bytes += actual_R * ROW_BYTES

    order = np.lexsort((r_ids, -exact_scores))[:top_k]
    result = [int(r_ids[i]) for i in order]

    # log(f"Step 7/7: exact re-ranked {actual_R} vectors -> returning {len(result)} IDs")
    return result, int(bytes_read), int(dist_bytes)


def retrieve(
    db, queries: np.ndarray, n_probe: int, top_k: int = 10
) -> tuple[list[list[int]], int, int]:
    """Runs retrieve_one per query and sums the two cost counters."""
    queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
    results = []
    total_bytes_read = 0
    total_dist_bytes = 0
    for query in queries:
        result, bytes_read, dist_bytes = retrieve_one(db, query, n_probe, top_k)
        results.append(result)
        total_bytes_read += bytes_read
        total_dist_bytes += dist_bytes
    return results, total_bytes_read, total_dist_bytes
