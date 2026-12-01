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
from .storage import open_binary, pread

# Rows of 8-byte coarse PQ codes read and scored per chunk during Stage A.
SCAN_CHUNK_ROWS = 200_000


def _read_bundle(path: str):
    """Read float16 rotation, 4 scales, and coarse/fine int8 PQ16x4 codebooks (10,256 B)."""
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

    c = min(K1, max(9, int(round(1.18 * (n_probe**0.68)))))
    R_fine = min(2048, max(128, int(round(14.5 * (n_probe**0.65)))))
    return K1, K2, c, R_fine


def _pread_indexed_runs(
    fd: int, sorted_indices: np.ndarray, record_bytes: int
) -> tuple[bytes, int]:
    """Read fixed-width records at sorted indices, coalescing contiguous runs."""
    n = len(sorted_indices)
    if n == 0:
        return b"", 0
    if n == 1:
        buf = pread(fd, record_bytes, int(sorted_indices[0]) * record_bytes)
        return buf, len(buf)

    breaks = np.flatnonzero(np.diff(sorted_indices) != 1) + 1
    starts = np.empty(len(breaks) + 1, dtype=np.int64)
    starts[0] = 0
    starts[1:] = breaks
    ends = np.empty(len(breaks) + 1, dtype=np.int64)
    ends[:-1] = breaks
    ends[-1] = n

    start_pos = sorted_indices[starts].tolist()
    run_lens = (ends - starts).tolist()

    chunks = [
        pread(fd, rl * record_bytes, sp * record_bytes)
        for sp, rl in zip(start_pos, run_lens)
    ]
    joined = b"".join(chunks)
    return joined, len(joined)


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
    """Dispatch: use the int8 navigation graph when its files exist, otherwise
    fall back to the IVF-PQ pipeline below. The check is a plain file-existence
    test; nothing is remembered between calls."""
    if os.path.exists(db.g_meta_path):
        from .graph_search import retrieve_one_graph

        return retrieve_one_graph(db, query, n_probe, top_k)
    return _retrieve_one_ivf(db, query, n_probe, top_k)


def _retrieve_one_ivf(
    db, query: np.ndarray, n_probe: int, top_k: int = 10
) -> tuple[list[int], int, int]:
    """
    Approximate-nearest-neighbour search for a single query vector.

    Zero-cache 2-level IVF-PQ pipeline (512 x 128 = 65,536 lists):
      1. Read 10,256 B bundle (float16 rot + 4 scales + cb1/cb2) & rotate query.
      2. Score K1 int8 super centroids -> top c (with probe-scaled gap filter).
      3. Score K2 packed int4 residual child centroids (32 B/child) per super
         -> pick top n_probe -> fetch only those P x 8 B metadata entries.
      4. Build two tiny 16x16 LUTs (coarse + fine additive PQ16x4).
      5. Stage A: scan 8 B/row coarse PQ codes -> keep top R_coarse.
      6. Stage B: fetch 8 B/row fine additive PQ codes for R_coarse survivors
         via vectorized coalesced preads -> keep top R_fine (<= 768).
      7. Stage C: fetch R_fine row IDs & raw float32 vectors -> exact top-k.
    """
    bytes_read = 0
    dist_bytes = 0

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

    K1, K2, c, R_fine = _infer_layout(db, n_probe)

    # 2. Super Centroid Scan (64 B int8 per super)
    with open_binary(db.super_path) as f:
        super_buf = f.read(K1 * SUPER_CENTROID_BYTES)

    super_i8 = np.frombuffer(super_buf, dtype=np.int8).reshape(K1, DIMENSION)
    bytes_read += len(super_buf)

    super_scores = (super_i8 @ q_rot) / super_scale
    dist_bytes += K1 * SUPER_CENTROID_BYTES

    probe_t = min(1.0, max(0.0, (float(np.log2(max(n_probe, 16))) - 5.0) / 5.6))
    super_gap = 0.32 + 0.22 * probe_t
    child_gap = 0.34 + 0.24 * probe_t

    top_c = np.argpartition(-super_scores, c - 1)[:c] if c < K1 else np.arange(K1)
    if n_probe < 750:
        max_super_score = float(np.max(super_scores[top_c]))
        keep_s = super_scores[top_c] >= (max_super_score - super_gap)
        if int(np.sum(keep_s)) >= min(8, len(top_c)):
            top_c = top_c[keep_s]

    # 3. Child Centroid Scan (32 B packed int4 residuals per child)
    q_even = q_rot[0::2]
    q_odd = q_rot[1::2]
    q_bias = 7.0 * float(np.sum(q_rot))
    inv_child_scale = 1.0 / float(child_scale)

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

            lo = (packed_c & 0x0F).astype(np.float32)
            hi = (packed_c >> 4).astype(np.float32)
            res_dots = ((lo @ q_even) + (hi @ q_odd) - q_bias) * inv_child_scale
            dist_bytes += run_s * K2 * CHILD_CENTROID_BYTES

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
    top_p_local = (
        np.argpartition(-all_c_scores, actual_probe - 1)[:actual_probe]
        if actual_probe < len(all_c_scores)
        else np.arange(len(all_c_scores))
    )
    if n_probe < 750:
        max_child_score = float(np.max(all_c_scores[top_p_local]))
        keep_c = all_c_scores[top_p_local] >= (max_child_score - child_gap)
        if int(np.sum(keep_c)) >= min(16, actual_probe):
            top_p_local = top_p_local[keep_c]

    probed_c_ids = all_c_ids[top_p_local]
    probed_basescores = all_c_scores[top_p_local]

    sort_c = np.argsort(probed_c_ids)
    probed_c_ids = probed_c_ids[sort_c]
    probed_basescores = probed_basescores[sort_c]

    n_probed = len(probed_c_ids)
    fd_meta = os.open(db.child_meta_path, os.O_RDONLY)
    try:
        meta_buf, br_meta = _pread_indexed_runs(fd_meta, probed_c_ids, CHILD_META_BYTES)
    finally:
        os.close(fd_meta)
    bytes_read += br_meta
    meta = np.frombuffer(meta_buf, dtype=CHILD_META_DTYPE)
    probed_offsets = meta["offset"].copy()
    probed_lengths = meta["length"].copy()

    # Soft candidate budget proportional to average list size (N / K_total)
    avg_list_rows = max(
        1, (os.path.getsize(db.codes_path) // PQ_CODE_BYTES) // (K1 * K2)
    )
    budget_mult = 1.15 if n_probe < 1200 else 1.20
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

    # 4. Build Stage A (coarse) and Stage B (fine) 16x16 LUTs
    q_sub = q_rot.reshape(M_SUBSPACES, SUB_DIM)
    lut_coarse = np.einsum("md,mkd->mk", q_sub, cb1_i8) / cb1_scale
    lut_fine = np.einsum("md,mkd->mk", q_sub, cb2_i8) / cb2_scale
    dist_bytes += 2 * CODEBOOK_BYTES  # 2 x 1,024 B = 2,048 B

    # 5. Stage A: Coarse 8-Byte PQ16x4 Scan
    sort_lists = np.argsort(probed_offsets)
    probed_offsets = probed_offsets[sort_lists]
    probed_lengths = probed_lengths[sort_lists]
    probed_basescores = probed_basescores[sort_lists]

    total_cands = int(np.sum(probed_lengths))
    if total_cands == 0:
        return [], int(bytes_read), int(dist_bytes)

    coarse_frac = 0.075 if n_probe < 200 else (0.060 if n_probe < 700 else 0.045)
    R_coarse = min(
        total_cands, max(R_fine * 8, min(32_000, int(total_cands * coarse_frac)))
    )

    best_scores = np.empty(0, dtype=np.float32)
    best_idx = np.empty(0, dtype=np.int64)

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
                dist_bytes += take * PQ_CODE_BYTES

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
                pos += take
                remaining -= take
    finally:
        os.close(fd_codes)

    # 6. Stage B: Fine 8-Byte Additive PQ16x4 Refinement (vectorized coalesced reads)
    order_pos = np.argsort(best_idx)
    surv_idx = best_idx[order_pos]
    surv_scores = best_scores[order_pos].copy()
    n_surv = len(surv_idx)

    fd_fine = os.open(db.codes_fine_path, os.O_RDONLY)
    try:
        fine_buf, br_fine = _pread_indexed_runs(fd_fine, surv_idx, PQ_CODE_BYTES)
    finally:
        os.close(fd_fine)
    bytes_read += br_fine
    fine_packed = np.frombuffer(fine_buf, dtype=np.uint8).reshape(n_surv, PQ_CODE_BYTES)

    surv_scores += _score_packed_4bit(fine_packed, lut_fine)
    dist_bytes += n_surv * PQ_CODE_BYTES

    actual_R = min(R_fine, n_surv)
    if n_surv > actual_R:
        top_r = np.argpartition(-surv_scores, actual_R - 1)[:actual_R]
        surv_scores = surv_scores[top_r]
        surv_idx = surv_idx[top_r]

    min_shortlist = min(len(surv_scores), max(top_k * 8, 96))
    if n_probe < 300 and len(surv_scores) > min_shortlist:
        kth_pos = min(len(surv_scores) - 1, top_k - 1)
        tenth_pq = float(np.partition(-surv_scores, kth_pos)[kth_pos]) * -1.0
        pq_gap = 0.20 + 0.08 * probe_t
        keep_r = surv_scores >= (tenth_pq - pq_gap)
        if int(np.sum(keep_r)) >= min_shortlist:
            surv_idx = surv_idx[keep_r]

    actual_R = len(surv_idx)
    surv_idx.sort()

    fd_ids = os.open(db.ids_path, os.O_RDONLY)
    try:
        ids_buf, br_ids = _pread_indexed_runs(fd_ids, surv_idx, ROW_ID_BYTES)
    finally:
        os.close(fd_ids)
    bytes_read += br_ids
    r_ids = np.frombuffer(ids_buf, dtype=np.uint32).copy()

    # 7. Stage C: Exact float32 Cosine Re-Ranking
    r_ids.sort()

    fd_db = os.open(db.db_path, os.O_RDONLY)
    try:
        raw_buf, br_raw = _pread_indexed_runs(fd_db, r_ids, ROW_BYTES)
    finally:
        os.close(fd_db)
    bytes_read += br_raw
    raw_vecs = np.frombuffer(raw_buf, dtype=np.float32).reshape(actual_R, DIMENSION)

    norms = np.linalg.norm(raw_vecs, axis=1) + 1e-12
    exact_scores = (raw_vecs @ q_norm) / norms
    dist_bytes += actual_R * ROW_BYTES

    order = np.lexsort((r_ids, -exact_scores))[:top_k]
    result = [int(r_ids[i]) for i in order]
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
