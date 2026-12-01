"""Query-time retrieval over the Sign-FWHT int4 (or legacy int8) navigation graph.

Zero caching between queries; every disk read goes through ``vec_index.storage``
so ``bytes_read`` matches OS read bytes exactly.
"""

from __future__ import annotations

import heapq
import os
import time

import numpy as np

from .config import (
    DIMENSION,
    G_EMPTY,
    G_INT4_LEVELS,
    G_META_BYTES,
    G_META_V2_BYTES,
    G_VEC4_BYTES,
    ROW_BYTES,
    ROW_ID_BYTES,
)
from .search import _pread_indexed_runs
from .storage import open_binary, pread

SEARCH_DEADLINE_S = 1.85  # exit beam search early to leave >=1.1s before 3s hard limit
RERANK_CLAMP_S = 2.15     # shrink exact raw-file seeks if disk is running slow
RERANK_SKIP_S = 2.45      # skip raw-file seeks altogether if close to deadline
BAND_Z = 3.0              # width of exact re-rank band in quantisation sigmas


def _fwht_apply(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply +-1 sign flips followed by normalized Walsh-Hadamard transform."""
    y = np.asarray(x, dtype=np.float32) * signs
    d = y.shape[-1]
    h = 1
    while h < d:
        y = y.reshape(d // (2 * h), 2, h)
        a = y[:, 0, :]
        b = y[:, 1, :]
        y = np.stack((a + b, a - b), axis=1).reshape(d)
        h *= 2
    return y / np.sqrt(float(d))


def _score_int4(
    buf: bytes, levels: np.ndarray, q_even: np.ndarray, q_odd: np.ndarray, mu_q: float
) -> np.ndarray:
    packed = np.frombuffer(buf, dtype=np.uint8).reshape(-1, G_VEC4_BYTES)
    return (levels[packed & 0x0F] @ q_even) + (levels[packed >> 4] @ q_odd) + mu_q


def read_meta(path: str):
    with open_binary(path) as f:
        buf = f.read()
    if len(buf) == G_META_V2_BYTES:
        off = 0
        signs = np.frombuffer(buf, dtype=np.int8, count=DIMENSION, offset=off).astype(np.float32)
        off += DIMENSION
        mu = np.frombuffer(buf, dtype=np.float32, count=DIMENSION, offset=off).copy()
        off += DIMENSION * 4
        levels = np.frombuffer(buf, dtype=np.float32, count=G_INT4_LEVELS, offset=off).copy()
        off += G_INT4_LEVELS * 4
        e_scale, sigma = np.frombuffer(buf, dtype=np.float32, count=2, offset=off)
        off += 8
        n, r, g, s = np.frombuffer(buf, dtype=np.uint32, count=4, offset=off)
        return (
            "v2",
            signs,
            mu,
            levels,
            float(e_scale),
            float(sigma),
            int(n),
            int(r),
            int(g),
            int(s),
            len(buf),
        )
    if len(buf) == G_META_BYTES:
        scales = np.frombuffer(buf, dtype=np.float32, count=DIMENSION).copy()
        entry_scale = float(np.frombuffer(buf, dtype=np.float32, count=1, offset=4 * DIMENSION)[0])
        n, r, g, s = np.frombuffer(buf, dtype=np.uint32, count=4, offset=4 * (DIMENSION + 1))
        return ("v1", scales, None, None, entry_scale, None, int(n), int(r), int(g), int(s), len(buf))
    raise ValueError(f"Unexpected graph meta file size: {len(buf)} bytes")


def params_from_knob(knob: int) -> tuple[int, int]:
    """Beam width L and batch expansion width W derived from the single knob."""
    L = max(10, int(knob))
    if L <= 48:
        W = 1
    elif L <= 160:
        W = 2
    elif L <= 400:
        W = 4
    elif L <= 800:
        W = 8
    else:
        W = 12
    return L, W


def _read_orig_ids(fd: int, internal: np.ndarray) -> tuple[np.ndarray, int]:
    if len(internal) == 0:
        return np.empty(0, dtype=np.int64), 0
    order = np.argsort(internal)
    sorted_int = internal[order]
    buf, br = _pread_indexed_runs(fd, sorted_int, ROW_ID_BYTES)
    vals = np.frombuffer(buf, dtype=np.uint32)
    out = np.empty(len(internal), dtype=np.int64)
    out[order] = vals
    return out, br


def retrieve_one_graph(db, query: np.ndarray, knob: int, top_k: int = 10):
    t_start = time.perf_counter()
    L, W = params_from_knob(knob)
    bytes_read = 0
    dist_bytes = 0

    q = np.asarray(query, dtype=np.float32).reshape(-1)
    q = q / (np.linalg.norm(q) + 1e-12)

    meta = read_meta(db.g_meta_path)
    version, payload, mu, levels, e_scale, sigma_cal, N, R, G, S, b = meta
    bytes_read += b

    if version == "v2":
        signs = payload
        q_rot = _fwht_apply(q, signs)
        mu_q = float(mu @ q)
        q_even = np.ascontiguousarray(q_rot[0::2], dtype=np.float32)
        q_odd = np.ascontiguousarray(q_rot[1::2], dtype=np.float32)
        dist_bytes += DIMENSION + ROW_BYTES
        sigma = sigma_cal
        vec_path = db.g_vec4_path
        entry1_path = db.g_entry1_path
        entry2_path = db.g_entry2_path
        vec_bytes = G_VEC4_BYTES
    else:
        scales = payload
        qs = (q * scales).astype(np.float32)
        q_entry = q / e_scale if e_scale > 0 else q
        sigma = float(np.sqrt(np.sum((q * scales) ** 2) / 12.0))
        vec_path = db.g_vec8_path
        entry1_path = getattr(db, "g_entry1_v1_path", db.g_entry1_path)
        entry2_path = getattr(db, "g_entry2_v1_path", db.g_entry2_path)
        vec_bytes = DIMENSION

    fd_vec = os.open(vec_path, os.O_RDONLY)
    fd_nbr = os.open(db.g_nbr_path, os.O_RDONLY)
    fd_ids = os.open(db.g_ids_path, os.O_RDONLY)
    fd_raw = os.open(db.db_path, os.O_RDONLY)
    try:
        # ---------------- 2. entry points ---------------------------------
        fd = os.open(entry1_path, os.O_RDONLY)
        try:
            buf = pread(fd, G * vec_bytes, 0)
        finally:
            os.close(fd)
        bytes_read += len(buf)
        dist_bytes += G * vec_bytes
        if version == "v2":
            s1 = _score_int4(buf, levels, q_even, q_odd, mu_q)
        else:
            s1 = np.frombuffer(buf, dtype=np.int8).reshape(G, DIMENSION).astype(np.float32) @ q_entry

        n_groups = min(G, 2 if L <= 32 else (3 if L <= 192 else 4))
        top_g = np.sort(np.argpartition(-s1, n_groups - 1)[:n_groups] if n_groups < G else np.arange(G))

        fd = os.open(entry2_path, os.O_RDONLY)
        try:
            e2_buf, br_e2 = _pread_indexed_runs(fd, top_g, S * vec_bytes)
        finally:
            os.close(fd)
        bytes_read += br_e2
        n_c2 = len(top_g) * S
        dist_bytes += n_c2 * vec_bytes
        if version == "v2":
            s2 = _score_int4(e2_buf, levels, q_even, q_odd, mu_q)
        else:
            s2 = np.frombuffer(e2_buf, dtype=np.int8).reshape(n_c2, DIMENSION).astype(np.float32) @ q_entry

        cell_ids = np.concatenate([np.arange(int(g) * S, (int(g) + 1) * S, dtype=np.int64) for g in top_g])
        n_seeds = min(len(cell_ids), 4 if L <= 32 else (6 if L <= 192 else 8))
        best_cells = np.sort(
            cell_ids[np.argpartition(-s2, n_seeds - 1)[:n_seeds] if n_seeds < len(cell_ids) else np.arange(len(cell_ids))]
        )

        fd = os.open(db.g_seed_path, os.O_RDONLY)
        try:
            seed_buf, br_sd = _pread_indexed_runs(fd, best_cells, ROW_ID_BYTES)
        finally:
            os.close(fd)
        bytes_read += br_sd
        seeds = list(dict.fromkeys(np.frombuffer(seed_buf, dtype=np.uint32).tolist()))

        # ---------------- 3. fast heapq beam search -----------------------
        def read_vecs_sorted(ids_list):
            nonlocal bytes_read, dist_bytes
            arr = np.sort(np.asarray(ids_list, dtype=np.int64))
            buf, br = _pread_indexed_runs(fd_vec, arr, vec_bytes)
            bytes_read += br
            dist_bytes += len(arr) * vec_bytes
            if version == "v2":
                sc_out = _score_int4(buf, levels, q_even, q_odd, mu_q)
            else:
                vecs = np.frombuffer(buf, dtype=np.int8).reshape(len(arr), DIMENSION).astype(np.float32)
                sc_out = vecs @ qs
            return arr, sc_out

        seen = set(seeds)
        s_ids, s_sc = read_vecs_sorted(seeds)

        beam_heap = []
        cand_heap = []
        R_pool = max(L, min(96, L + 64))
        rerank_heap = [] if R_pool > L else None
        top_m = min(20, L)
        top_m_heap = []

        for v, sv in zip(s_ids.tolist(), s_sc.tolist()):
            if len(beam_heap) < L:
                heapq.heappush(beam_heap, (sv, v))
                heapq.heappush(cand_heap, (-sv, v))
            elif sv > beam_heap[0][0]:
                heapq.heapreplace(beam_heap, (sv, v))
                heapq.heappush(cand_heap, (-sv, v))
            if rerank_heap is not None:
                if len(rerank_heap) < R_pool:
                    heapq.heappush(rerank_heap, (sv, v))
                elif sv > rerank_heap[0][0]:
                    heapq.heapreplace(rerank_heap, (sv, v))
            if len(top_m_heap) < top_m:
                heapq.heappush(top_m_heap, sv)
            elif sv > top_m_heap[0]:
                heapq.heapreplace(top_m_heap, sv)

        row_bytes = R * 4
        read_deg = min(R, 20) if (version == "v2" and L <= 48 and R > 20) else R
        read_nbr_bytes = read_deg * 4
        empty_u32 = int(G_EMPTY)
        n_exp = 0
        no_improve = 0
        min_exp = max(28, L // 2) if L < 120 else max(32, L // 3)
        patience = max(20, L // 3) if L < 120 else max(24, L // 4)
        enable_early_stop = L >= 64

        while cand_heap:
            if time.perf_counter() - t_start > SEARCH_DEADLINE_S:
                break
            if (
                enable_early_stop
                and n_exp >= min_exp
                and no_improve >= patience
                and len(top_m_heap) >= top_m
                and -cand_heap[0][0] < top_m_heap[0] - 2.5 * sigma
            ):
                break

            thresh = beam_heap[0][0] if len(beam_heap) >= L else -1e30
            take = []
            while cand_heap and len(take) < W:
                neg_s, u = cand_heap[0]
                if -neg_s < thresh:
                    cand_heap.clear()
                    break
                heapq.heappop(cand_heap)
                take.append(u)
            if not take:
                break

            n_exp += len(take)
            if len(take) == 1:
                nbr_buf = pread(fd_nbr, read_nbr_bytes, take[0] * row_bytes)
                bytes_read += len(nbr_buf)
            elif read_deg == R:
                take_arr = np.sort(np.asarray(take, dtype=np.int64))
                nbr_buf, br_n = _pread_indexed_runs(fd_nbr, take_arr, row_bytes)
                bytes_read += br_n
            else:
                take_arr = np.sort(np.asarray(take, dtype=np.int64))
                chunks = [pread(fd_nbr, read_nbr_bytes, int(u) * row_bytes) for u in take_arr]
                nbr_buf = b"".join(chunks)
                bytes_read += len(nbr_buf)

            cand_set = set(np.frombuffer(nbr_buf, dtype=np.uint32).tolist())
            cand_set.discard(empty_u32)
            new = list(cand_set - seen)
            if not new:
                no_improve += len(take)
                continue
            seen.update(new)

            n_ids, n_sc = read_vecs_sorted(new)
            improved = False
            b_full = len(beam_heap) >= L
            r_full = rerank_heap is not None and len(rerank_heap) >= R_pool

            for v, sv in zip(n_ids.tolist(), n_sc.tolist()):
                if not b_full:
                    heapq.heappush(beam_heap, (sv, v))
                    heapq.heappush(cand_heap, (-sv, v))
                    b_full = len(beam_heap) >= L
                elif sv > beam_heap[0][0]:
                    heapq.heapreplace(beam_heap, (sv, v))
                    heapq.heappush(cand_heap, (-sv, v))

                if rerank_heap is not None:
                    if not r_full:
                        heapq.heappush(rerank_heap, (sv, v))
                        r_full = len(rerank_heap) >= R_pool
                    elif sv > rerank_heap[0][0]:
                        heapq.heapreplace(rerank_heap, (sv, v))

                if len(top_m_heap) < top_m:
                    heapq.heappush(top_m_heap, sv)
                    improved = True
                elif sv > top_m_heap[0]:
                    heapq.heapreplace(top_m_heap, sv)
                    improved = True

            no_improve = 0 if improved else (no_improve + len(take))

        # ---------------- 4. exact membership re-rank ---------------------
        pool = rerank_heap if rerank_heap is not None else beam_heap
        if not pool:
            return [], int(bytes_read), int(dist_bytes)

        pool_sorted = sorted(pool, key=lambda x: -x[0])
        ids = np.array([v for _, v in pool_sorted], dtype=np.int64)
        sc = np.array([s for s, _ in pool_sorted], dtype=np.float32)

        k = min(top_k, len(ids))
        elapsed = time.perf_counter() - t_start
        if elapsed > RERANK_SKIP_S:
            fin_ids, br_id = _read_orig_ids(fd_ids, ids[:k])
            bytes_read += br_id
            return [int(x) for x in fin_ids[:k]], int(bytes_read), int(dist_bytes)

        delta = BAND_Z * sigma
        t = float(sc[k - 1])
        sure = np.flatnonzero(sc > t + delta)[:k]
        need = k - len(sure)

        if need == 0:
            fin_ids, br_id = _read_orig_ids(fd_ids, ids[sure])
            bytes_read += br_id
            return [int(x) for x in fin_ids[:k]], int(bytes_read), int(dist_bytes)

        mask = np.ones(len(sc), dtype=bool)
        mask[sure] = False
        mask &= sc >= t - delta
        band = np.flatnonzero(mask)
        max_cap = 16 if elapsed > RERANK_CLAMP_S else 96
        band_cap = max(need, min(len(band), 2 * k + L // 8, max_cap))
        band = band[:band_cap]

        if len(band) <= need:
            pick = np.concatenate([sure, band])
            fin_internal = ids[pick]
            order_scores = sc[pick]
            fin_ids, br_id = _read_orig_ids(fd_ids, fin_internal)
            bytes_read += br_id
            if len(fin_internal) < k:
                rest = np.setdiff1d(np.arange(len(ids)), pick)[: k - len(fin_internal)]
                extra, br_ex = _read_orig_ids(fd_ids, ids[rest])
                bytes_read += br_ex
                fin_ids = np.concatenate([fin_ids, extra])
                order_scores = np.concatenate([order_scores, sc[rest]])
            o = np.argsort(-order_scores, kind="stable")
            return [int(x) for x in fin_ids[o][:k]], int(bytes_read), int(dist_bytes)

        sure_internal = ids[sure]
        band_internal = ids[band]
        all_internal = np.concatenate([sure_internal, band_internal])
        all_orig, br_id = _read_orig_ids(fd_ids, all_internal)
        bytes_read += br_id
        sure_orig = all_orig[: len(sure_internal)]
        band_orig = all_orig[len(sure_internal):]

        order_b = np.argsort(band_orig)
        band_sorted = band_orig[order_b]
        raw_buf, br_raw = _pread_indexed_runs(fd_raw, band_sorted, ROW_BYTES)
        bytes_read += br_raw
        rows = np.frombuffer(raw_buf, dtype=np.float32).reshape(len(band_sorted), DIMENSION)
        rows = rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-12)
        ex = rows @ q
        dist_bytes += len(band_sorted) * ROW_BYTES

        sel = np.lexsort((band_sorted, -ex))[:need]
        fin = np.concatenate([sure_orig, band_sorted[sel]])
        fin_sc = np.concatenate([sc[sure] + 100.0, ex[sel]])
        o = np.lexsort((fin, -fin_sc))
        return [int(x) for x in fin[o][:k]], int(bytes_read), int(dist_bytes)
    finally:
        for f in (fd_vec, fd_nbr, fd_ids, fd_raw):
            os.close(f)
