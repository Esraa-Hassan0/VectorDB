"""Query-time retrieval: coarse scan -> PQ scan -> shortlist -> exact re-rank.

No state survives a call: every file is opened, read and closed inside
``retrieve_one``; nothing is stored on ``db`` or at module level.
"""

from __future__ import annotations

import math
import os

import numpy as np

from .config import (
    CHILD_DTYPE,
    CHILD_RECORD_BYTES,
    CODEBOOK_BYTES,
    DIMENSION,
    INT8_BYTES,
    INT8_CENTROID_CMP_BYTES,
    M_SUBSPACES,
    MIN_SUPERS,
    POOL_FACTOR,
    PQ_CODE_BYTES,
    PQ_CODEBOOK_SIZE,
    PQ_CODEWORD_CMP_BYTES,
    PQ_SCAN_CMP_BYTES,
    R2_FLOOR,
    R2_SLOPE,
    R1_FRAC_PROBES,
    R1_FRAC_VALUES,
    R_FLOOR,
    R_SLOPE,
    RERANK_CMP_BYTES,
    ROT_MATRIX_BYTES,
    ROTATION_ROW_CMP_BYTES,
    ROW_BYTES,
    ROW_ID_BYTES,
    SCALE_BYTES,
    SCAN_CHUNK_ROWS,
    SUB_DIM,
    SUPER_CENTROID_BYTES,
    VEC8_CMP_BYTES,
    VEC8_SCALE_BYTES,
)
from .storage import open_binary, pread


def _read_bundle(path: str):
    """Rotation (f32) + int8 scale (f32) + PQ codebook (f16) + refine scales (f32), one pass."""
    with open_binary(path) as f:
        rot_buf = f.read(ROT_MATRIX_BYTES)
        scale_buf = f.read(SCALE_BYTES)
        cb_buf = f.read(CODEBOOK_BYTES)
        s8_buf = f.read(VEC8_SCALE_BYTES)
    rot = np.frombuffer(rot_buf, dtype=np.float32).reshape(DIMENSION, DIMENSION)
    scale = np.frombuffer(scale_buf, dtype=np.float32)[0]
    cb = (
        np.frombuffer(cb_buf, dtype=np.float16)
        .reshape(M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM)
        .astype(np.float32)
    )
    s8 = np.frombuffer(s8_buf, dtype=np.float32)
    nbytes = len(rot_buf) + len(scale_buf) + len(cb_buf) + len(s8_buf)
    return rot, scale, cb, s8, nbytes


def _plan(db, n_probe, pool_factor):
    """Derive (K1, K2, c, R) from file sizes and the knob. Nothing is cached."""
    K1 = os.path.getsize(db.super_path) // SUPER_CENTROID_BYTES
    K2 = (os.path.getsize(db.child_path) // CHILD_RECORD_BYTES) // K1
    # c supers are opened so that their children form a pool of ~pool_factor*P
    # candidates for the "best P children" selection (was: P/4 supers, which
    # opened ALL 256 supers for P >= 1024 -- a flat scan of 32k centroids).
    c = int(min(K1, max(MIN_SUPERS, math.ceil(pool_factor * n_probe / K2))))
    return K1, K2, c


def _batches(offs, lens, bases, max_rows):
    """Group probed lists (sorted by file offset) into scan batches <= max_rows."""
    cur = []
    rows = 0
    for off, ln, bs in zip(offs, lens, bases):
        off, ln = int(off), int(ln)
        while ln > 0:  # split pathological lists so a batch stays bounded
            take = min(ln, max_rows)
            if cur and rows + take > max_rows:
                yield cur
                cur, rows = [], 0
            cur.append((off, take, bs))
            rows += take
            off += take
            ln -= take
    if cur:
        yield cur


def retrieve_one(
    db,
    query: np.ndarray,
    n_probe: int,
    top_k: int = 10,
    *,
    pool_factor: float = POOL_FACTOR,
    r_floor: int = R_FLOOR,
    r1_frac: float | None = None,
    r_slope: float = 0.0,
    r2_floor: int = R2_FLOOR,
    r2_slope: float = R2_SLOPE,
    refine: bool = True,
    query_int8: bool = True,
) -> tuple[list[int], int, int]:
    """Approximate top-k for one query.

    n_probe = number of child inverted lists scanned (the accuracy/cost knob).
    Returns (row ids, bytes_read, dist_bytes); every dist_bytes term is
    comparisons * bytes-per-comparison (see config.py).
    """
    bytes_read = 0
    dist_bytes = 0

    # 1. normalise + rotate ------------------------------------------------
    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q_norm = q / (np.linalg.norm(q) + 1e-12)
    rot, i8_scale, codebook, vec8_scale, nb = _read_bundle(db.rot_cb_path)
    bytes_read += nb
    q_rot = q_norm @ rot
    dist_bytes += DIMENSION * ROTATION_ROW_CMP_BYTES  # 64 comparisons x 256 B

    K1, K2, c = _plan(db, n_probe, pool_factor)

    # Coarse scans compare int8 centroids with an int8 copy of the query, so the
    # "64 bytes per comparison" claim is true for BOTH operands.
    if query_int8:
        q_scale = 127.0 / (float(np.max(np.abs(q_rot))) + 1e-12)
        q_c = np.clip(np.rint(q_rot * q_scale), -127, 127).astype(np.float32)
        deq = np.float32(i8_scale * q_scale)
    else:
        q_c, deq = q_rot, i8_scale

    # 2. super scan --------------------------------------------------------
    with open_binary(db.super_path) as f:
        sbuf = f.read(K1 * SUPER_CENTROID_BYTES)
    bytes_read += len(sbuf)
    super_i8 = np.frombuffer(sbuf, dtype=np.int8).reshape(K1, DIMENSION)
    super_scores = (super_i8.astype(np.float32) @ q_c) / deq
    dist_bytes += K1 * INT8_CENTROID_CMP_BYTES
    top_c = np.argpartition(-super_scores, c - 1)[:c]

    # 3. child scan (only the c chosen supers) -----------------------------
    block = K2 * CHILD_RECORD_BYTES
    sc_l, off_l, len_l = [], [], []
    fd = os.open(db.child_path, os.O_RDONLY)
    try:
        for s_id in np.sort(top_c):
            buf = pread(fd, block, int(s_id) * block)
            bytes_read += len(buf)
            meta = np.frombuffer(buf, dtype=CHILD_DTYPE)
            sc_l.append((meta["centroid"].astype(np.float32) @ q_c) / deq)
            dist_bytes += K2 * INT8_CENTROID_CMP_BYTES
            off_l.append(meta["offset"])
            len_l.append(meta["length"])
    finally:
        os.close(fd)
    all_s = np.concatenate(sc_l)
    all_o = np.concatenate(off_l)
    all_n = np.concatenate(len_l)
    probe = min(n_probe, len(all_s))
    if probe <= 0:
        return [], int(bytes_read), int(dist_bytes)
    sel = np.argpartition(-all_s, probe - 1)[:probe]
    order = np.argsort(all_o[sel])  # ascending file offset -> forward reads
    p_off, p_len, p_base = all_o[sel][order], all_n[sel][order], all_s[sel][order]

    # PQ shortlist size: a fraction of the rows we are about to scan (known now from the
    # list lengths), so it follows list-size imbalance instead of assuming ~610 rows/list.
    n_cand = int(p_len.sum())
    if r1_frac is None:
        r1_frac = float(np.interp(n_probe, R1_FRAC_PROBES, R1_FRAC_VALUES))
    R = int(max(r_floor, r_slope * n_probe, math.ceil(r1_frac * n_cand)))

    # 4. PQ lookup table (shared by all lists thanks to inner product) -----
    lut = np.einsum("md,mkd->mk", q_rot.reshape(M_SUBSPACES, SUB_DIM), codebook)
    dist_bytes += M_SUBSPACES * PQ_CODEBOOK_SIZE * PQ_CODEWORD_CMP_BYTES  # 4096 x 16 B

    # 5. PQ scan, many lists per vectorised batch --------------------------
    best_s = np.empty(0, dtype=np.float32)
    best_i = np.empty(0, dtype=np.int64)
    best_b = np.empty(
        0, dtype=np.float32
    )  # list (centroid) score of each shortlisted row
    scanned = 0
    fd = os.open(db.codes_path, os.O_RDONLY)
    try:
        for batch in _batches(p_off, p_len, p_base, SCAN_CHUNK_ROWS):
            parts = []
            region_start = region_end = None
            for off, ln, _ in batch:  # coalesce physically adjacent lists
                if region_end == off:
                    region_end += ln
                else:
                    if region_start is not None:
                        parts.append(
                            pread(
                                fd,
                                (region_end - region_start) * PQ_CODE_BYTES,
                                region_start * PQ_CODE_BYTES,
                            )
                        )
                    region_start, region_end = off, off + ln
            parts.append(
                pread(
                    fd,
                    (region_end - region_start) * PQ_CODE_BYTES,
                    region_start * PQ_CODE_BYTES,
                )
            )
            raw = b"".join(parts)
            bytes_read += len(raw)
            lens = np.fromiter((b[1] for b in batch), dtype=np.int64, count=len(batch))
            offs = np.fromiter((b[0] for b in batch), dtype=np.int64, count=len(batch))
            bases = np.fromiter(
                (b[2] for b in batch), dtype=np.float32, count=len(batch)
            )
            n = int(lens.sum())
            codes = np.frombuffer(raw, dtype=np.uint8).reshape(n, M_SUBSPACES)

            base_rows = np.repeat(bases, lens)
            scores = base_rows.copy()
            for m in range(M_SUBSPACES):
                scores += lut[m, codes[:, m]]
            dist_bytes += n * PQ_SCAN_CMP_BYTES
            pos = np.arange(n, dtype=np.int64) + np.repeat(
                offs - (np.cumsum(lens) - lens), lens
            )

            if best_s.size >= R:  # only rows that can enter the top-R matter
                keep = scores > best_s.min()
                scores, pos, base_rows = scores[keep], pos[keep], base_rows[keep]
            ms = np.concatenate((best_s, scores))
            mi = np.concatenate((best_i, pos))
            mb = np.concatenate((best_b, base_rows))
            if ms.size > R:
                k = np.argpartition(-ms, R - 1)[:R]
                ms, mi, mb = ms[k], mi[k], mb[k]
            best_s, best_i, best_b = ms, mi, mb
            scanned += n
    finally:
        os.close(fd)

    if scanned == 0:
        return [], int(bytes_read), int(dist_bytes)

    # 6. int8 refine: re-score the PQ shortlist with 64-byte int8 vectors --------
    # (positions are in list order, same as codes.u8, so no id lookup is needed yet)
    srt = np.argsort(best_i)
    best_i, best_b = best_i[srt], best_b[srt]
    if refine:
        qp = (
            q_rot / vec8_scale
        )  # query expressed in the int8 grid of the stored residuals
        t = 127.0 / (float(np.max(np.abs(qp))) + 1e-12)
        q8 = np.clip(np.rint(qp * t), -127, 127).astype(np.float32)
        x8 = np.empty((len(best_i), DIMENSION), dtype=np.int8)
        fd = os.open(db.vec8_path, os.O_RDONLY)
        try:
            for i, p in enumerate(best_i):
                buf = pread(fd, DIMENSION * INT8_BYTES, int(p) * DIMENSION * INT8_BYTES)
                bytes_read += len(buf)
                x8[i] = np.frombuffer(buf, dtype=np.int8)
        finally:
            os.close(fd)
        # score = q.centroid (already known from the coarse scan) + q.residual (int8 x int8)
        approx = best_b + (x8.astype(np.float32) @ q8) / np.float32(t)
        dist_bytes += len(best_i) * VEC8_CMP_BYTES
        R2 = int(max(r2_floor, r2_slope * n_probe))
        if len(best_i) > R2:
            keep = np.sort(np.argpartition(-approx, R2 - 1)[:R2])
            best_i = best_i[keep]

    # 7. shortlist row ids (only for rows that reach the exact stage) -----------
    r_ids = np.empty(len(best_i), dtype=np.uint32)
    fd = os.open(db.ids_path, os.O_RDONLY)
    try:
        for i, p in enumerate(best_i):
            buf = pread(fd, ROW_ID_BYTES, int(p) * ROW_ID_BYTES)
            bytes_read += len(buf)
            r_ids[i] = np.frombuffer(buf, dtype=np.uint32)[0]
    finally:
        os.close(fd)

    # 8. exact float32 re-rank ---------------------------------------------------
    r_ids.sort()
    vecs = np.empty((len(r_ids), DIMENSION), dtype=np.float32)
    fd = os.open(db.db_path, os.O_RDONLY)
    try:
        for i, rid in enumerate(r_ids):
            buf = pread(fd, ROW_BYTES, int(rid) * ROW_BYTES)
            bytes_read += len(buf)
            vecs[i] = np.frombuffer(buf, dtype=np.float32)
    finally:
        os.close(fd)
    exact = (vecs @ q_norm) / (np.linalg.norm(vecs, axis=1) + 1e-12)
    dist_bytes += len(r_ids) * RERANK_CMP_BYTES
    top = np.lexsort((r_ids, -exact))[:top_k]  # ties -> lower row id
    return [int(r_ids[i]) for i in top], int(bytes_read), int(dist_bytes)


def retrieve(db, queries, n_probe: int, top_k: int = 10):
    """Runs retrieve_one per query and sums the two cost counters."""
    queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
    results, tb, td = [], 0, 0
    for q in queries:
        r, b, d = retrieve_one(db, q, n_probe, top_k)
        results.append(r)
        tb += b
        td += d
    return results, tb, td
