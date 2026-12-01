"""Query-time retrieval over the int8 navigation graph (zero caching).

Pipeline for one query (everything is read from disk inside the call):
  1. read meta (scales, N, R, G, S)                         -> bytes_read
  2. entry: score G level-1 centroids, then S level-2 centroids of the best
     four groups, take the best eight cells' seed nodes
  3. best-first beam search of width L (= the public knob). Expanding a node
     reads its neighbour row (R*4 B); every neighbour not seen before in this
     query has its 64 B int8 vector read and scored.
  4. membership re-rank: only candidates whose int8 score lies within a
     quantisation-error band around the 10th best are read in float32.
"""

from __future__ import annotations

import os
import time

import numpy as np

from .config import (
    DIMENSION, G_EMPTY, G_META_BYTES, G_META_FLOATS, ROW_BYTES, ROW_ID_BYTES,
)
from .storage import pread

DEADLINE_S = 2.4   # soft per-query wall clock guard (the hard limit is 3 s)
BAND_Z = 2.5       # width of the exact re-rank band in quantisation sigmas
ENTRY_GROUP_PROBES = 4
ENTRY_SEEDS = 8


def read_meta(path: str):
    with open(path, "rb") as f:
        buf = f.read(G_META_BYTES)
    from .storage import _record
    _record(len(buf))
    scales = np.frombuffer(buf, dtype=np.float32, count=DIMENSION).copy()
    entry_scale = float(np.frombuffer(buf, dtype=np.float32, count=1, offset=4 * DIMENSION)[0])
    n, r, g, s = np.frombuffer(buf, dtype=np.uint32, count=4, offset=4 * G_META_FLOATS)
    return scales, entry_scale, int(n), int(r), int(g), int(s), len(buf)


def params_from_knob(knob: int):
    """Everything derived from the single public integer (the beam width L)."""
    L = max(10, int(knob))
    # one expansion per step until the beam is wide, then a few at once to
    # keep Python overhead small (the work counted is identical per node)
    W = 1 if L <= 128 else (2 if L <= 512 else 4)
    return L, W


def retrieve_one_graph(db, query, knob, top_k=10):
    t_start = time.perf_counter()
    L, W = params_from_knob(knob)
    bytes_read = 0
    dist_bytes = 0

    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-12)

    scales, e_scale, N, R, G, S, b = read_meta(db.g_meta_path)
    bytes_read += b
    qs = (q * scales).astype(np.float32)               # dot(v_int8, qs) ~= dot(x, q)
    q_entry = q / e_scale if e_scale > 0 else q

    fd_vec = os.open(db.g_vec8_path, os.O_RDONLY)
    fd_nbr = os.open(db.g_nbr_path, os.O_RDONLY)
    fd_ids = os.open(db.g_ids_path, os.O_RDONLY)
    fd_raw = os.open(db.db_path, os.O_RDONLY)
    try:
        # ---------------- 2. entry points ---------------------------------
        fd = os.open(db.g_entry1_path, os.O_RDONLY)
        try:
            buf = pread(fd, G * DIMENSION, 0)
        finally:
            os.close(fd)
        bytes_read += len(buf)
        c1 = np.frombuffer(buf, dtype=np.int8).reshape(G, DIMENSION).astype(np.float32)
        s1 = c1 @ q_entry
        dist_bytes += G * DIMENSION
        # A narrow group probe can miss the right local cell even when its
        # group centroid ranks just below the top two.  Probe more groups,
        # then choose seeds globally among their child cells.
        n_groups = min(ENTRY_GROUP_PROBES, G)
        top_g = np.argsort(-s1)[:n_groups]

        fd = os.open(db.g_entry2_path, os.O_RDONLY)
        try:
            parts = [pread(fd, S * DIMENSION, int(g) * S * DIMENSION) for g in top_g]
        finally:
            os.close(fd)
        bytes_read += sum(len(p) for p in parts)
        c2 = np.frombuffer(b"".join(parts), dtype=np.int8).reshape(-1, DIMENSION).astype(np.float32)
        s2 = c2 @ q_entry
        dist_bytes += len(c2) * DIMENSION
        cell_ids = np.concatenate([np.arange(int(g) * S, (int(g) + 1) * S) for g in top_g])
        n_cells = min(ENTRY_SEEDS, len(cell_ids))
        best_cells = cell_ids[np.argsort(-s2)[:n_cells]]

        fd = os.open(db.g_seed_path, os.O_RDONLY)
        try:
            seeds = [int(np.frombuffer(pread(fd, 4, int(c) * 4), dtype=np.uint32)[0]) for c in best_cells]
        finally:
            os.close(fd)
        bytes_read += 4 * len(seeds)
        seeds = list(dict.fromkeys(seeds))

        # ---------------- 3. beam search -----------------------------------
        def read_vecs(ids_list):
            nonlocal bytes_read, dist_bytes
            out = np.empty((len(ids_list), DIMENSION), dtype=np.int8)
            for i, v in enumerate(ids_list):
                out[i] = np.frombuffer(pread(fd_vec, DIMENSION, v * DIMENSION), dtype=np.int8)
            bytes_read += len(ids_list) * DIMENSION
            dist_bytes += len(ids_list) * DIMENSION
            return out.astype(np.float32) @ qs

        seen = set(seeds)
        ids = np.array(seeds, dtype=np.int64)
        sc = read_vecs(seeds)
        o = np.argsort(-sc)[:L]
        ids, sc = ids[o], sc[o]
        expd = np.zeros(len(ids), dtype=bool)
        row_bytes = R * 4
        while True:
            pending = np.flatnonzero(~expd)
            if len(pending) == 0:
                break
            if time.perf_counter() - t_start > DEADLINE_S:
                break
            take = pending[:W]
            expd[take] = True
            new = []
            for p in take:
                raw = np.frombuffer(pread(fd_nbr, row_bytes, int(ids[p]) * row_bytes), dtype=np.uint32)
                bytes_read += row_bytes
                for v in raw[raw != G_EMPTY].tolist():
                    if v not in seen:
                        seen.add(v)
                        new.append(v)
            if not new:
                continue
            s_new = read_vecs(new)
            ids = np.concatenate([ids, np.array(new, dtype=np.int64)])
            sc = np.concatenate([sc, s_new])
            expd = np.concatenate([expd, np.zeros(len(new), dtype=bool)])
            o = np.argsort(-sc)[:L]
            ids, sc, expd = ids[o], sc[o], expd[o]

        # ---------------- 4. membership re-rank ----------------------------
        k = min(top_k, len(ids))
        sigma = float(np.sqrt(np.sum((q * scales) ** 2) / 12.0))
        delta = BAND_Z * sigma
        t = float(sc[k - 1])
        sure = np.flatnonzero(sc > t + delta)[:k]
        band = np.flatnonzero((sc <= t + delta) & (sc >= t - delta))
        band_cap = max(4, min(len(band), 2 * k + L // 8))
        band = band[np.argsort(np.abs(sc[band] - t))[:band_cap]]
        need = k - len(sure)
        if len(band) <= need:                    # nothing to decide
            pick = np.concatenate([sure, band])
            fin_internal = ids[pick]
            order_scores = sc[pick]
            fin_ids = _read_orig_ids(fd_ids, fin_internal)
            bytes_read += len(fin_internal) * ROW_ID_BYTES
            # fill up if still short (tiny pools)
            if len(fin_internal) < k:
                rest = np.setdiff1d(np.arange(len(ids)), pick)[: k - len(fin_internal)]
                extra = _read_orig_ids(fd_ids, ids[rest])
                bytes_read += len(rest) * ROW_ID_BYTES
                fin_ids = np.concatenate([fin_ids, extra])
                order_scores = np.concatenate([order_scores, sc[rest]])
            o = np.argsort(-order_scores, kind="stable")
            return [int(x) for x in fin_ids[o][:k]], int(bytes_read), int(dist_bytes)

        sure_internal = ids[sure]
        band_internal = ids[band]
        all_internal = np.concatenate([sure_internal, band_internal])
        all_orig = _read_orig_ids(fd_ids, all_internal)
        bytes_read += len(all_internal) * ROW_ID_BYTES
        sure_orig = all_orig[: len(sure_internal)]
        band_orig = all_orig[len(sure_internal):]
        # exact float32 for band rows only (sorted for locality)
        order_b = np.argsort(band_orig)
        rows = np.empty((len(band_orig), DIMENSION), dtype=np.float32)
        for j in order_b:
            buf = pread(fd_raw, ROW_BYTES, int(band_orig[j]) * ROW_BYTES)
            rows[j] = np.frombuffer(buf, dtype=np.float32)
        bytes_read += len(band_orig) * ROW_BYTES
        dist_bytes += len(band_orig) * ROW_BYTES
        rows = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)
        ex = rows @ q
        sel = np.lexsort((band_orig, -ex))[:need]
        fin = np.concatenate([sure_orig, band_orig[sel]])
        fin_sc = np.concatenate([np.full(len(sure_orig), np.inf), ex[sel]])
        o = np.lexsort((fin, -fin_sc))
        return [int(x) for x in fin[o][:k]], int(bytes_read), int(dist_bytes)
    finally:
        for f in (fd_vec, fd_nbr, fd_ids, fd_raw):
            os.close(f)


def _read_orig_ids(fd, internal):
    out = np.empty(len(internal), dtype=np.uint32)
    for i, v in enumerate(internal.tolist()):
        out[i] = np.frombuffer(pread(fd, ROW_ID_BYTES, v * ROW_ID_BYTES), dtype=np.uint32)[0]
    return out.astype(np.int64)
