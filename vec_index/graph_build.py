"""Offline build of the int8 navigation graph index.

Steps (all streaming; peak RAM is a few GB even for 20M rows):
  1. spherical k-means on a sample -> K clusters of ~CLUSTER_ROWS rows;
     rows are renumbered cluster by cluster (neighbouring rows sit close in
     the files, which keeps real disk reads local)
  2. candidate kNN: every row is compared (exactly, BLAS) with all rows of the
     T clusters nearest to its own cluster
  3. NN-descent style refinement: neighbours-of-neighbours rounds
  4. RNG-style diversification of each candidate list down to R_FWD edges
  5. reverse-edge merge (undirected links) up to R edges
  6. int8 vectors, original-id table, two-level entry structure
"""

from __future__ import annotations

import gc
import os
import shutil

import numpy as np

from .build import kmeans2
from .config import (
    DIMENSION, G_EMPTY, G_ENTRY1_SUFFIX, G_ENTRY2_SUFFIX, G_IDS_SUFFIX,
    G_META_SUFFIX, G_NBR_SUFFIX, G_SEED_SUFFIX, G_VEC8_SUFFIX, ROW_BYTES,
)
from .progress import step_logger

CLUSTER_ROWS = 1500     # average rows per build cluster
POOL_CLUSTERS = 12      # candidate pool = this many nearest clusters (incl. own)
M_CAND = 64             # candidates kept per row before pruning
R_FWD = 32              # diversified forward edges
R_MAX = 40              # final degree incl. reverse edges
NND_ROUNDS = 4
ENTRY_G = 32
ENTRY_S = 16
BATCH = 100_000


def _norm_rows(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _read_block(mm, a, b):
    return _norm_rows(mm[a:b])


# ----------------------------------------------------------------------
def _cluster_and_order(mm, N, log, rng):
    K = max(8, N // CLUSTER_ROWS)
    n_samp = int(min(N, max(40 * K, 100_000), 800_000))
    idx = np.sort(rng.choice(N, size=n_samp, replace=False))
    samp = _norm_rows(mm[idx])
    log(f"k-means: K={K}, sample={n_samp}")
    C, _ = kmeans2(samp, K, iter=8, seed=0, spherical=True)
    C = C.astype(np.float32)
    labels = np.empty(N, dtype=np.int32)
    step = int(max(1000, min(BATCH, 50_000_000 // K)))   # keep rows*K floats ~200 MB
    for s in range(0, N, step):
        e = min(N, s + step)
        labels[s:e] = np.argmax(_read_block(mm, s, e) @ C.T, axis=1)
    order = np.argsort(labels, kind="stable").astype(np.uint32)
    lab_sorted = labels[order]
    del labels
    return C, order, lab_sorted, samp


def _write_sorted_f16(mm, order, path, N):
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(N, DIMENSION))
    for s in range(0, N, 50_000):
        e = min(N, s + 50_000)
        src = order[s:e].astype(np.int64)
        srt = np.argsort(src)                       # read the DB in ascending order
        blk = np.empty((e - s, DIMENSION), dtype=np.float32)
        blk[srt] = mm[src[srt]]
        out[s:e] = _norm_rows(blk).astype(np.float16)
    out.flush()
    return out


def _knn_candidates(X, lab_sorted, C, nbr_path, N, log):
    K = len(C)
    starts = np.searchsorted(lab_sorted, np.arange(K + 1))
    T = min(POOL_CLUSTERS, K)
    near = np.empty((K, T), dtype=np.int64)
    for s in range(0, K, 1000):                      # never form the full K x K matrix
        e = min(K, s + 1000)
        sc = C[s:e] @ C.T
        sc[np.arange(e - s), np.arange(s, e)] = 2.0   # a cluster is always in its own pool
        near[s:e] = np.argpartition(-sc, T - 1, axis=1)[:, :T]
    nbr = np.lib.format.open_memmap(nbr_path, mode="w+", dtype=np.int32, shape=(N, M_CAND))
    for c in range(K):
        a, b = int(starts[c]), int(starts[c + 1])
        if b == a:
            continue
        pool_ids = np.concatenate([np.arange(starts[j], starts[j + 1]) for j in near[c]])
        P = X[np.sort(pool_ids)].astype(np.float32)
        pool_ids = np.sort(pool_ids)
        blk = int(max(50, min(600, 40_000_000 // max(1, len(pool_ids)))))
        for s in range(a, b, blk):
            e = min(b, s + blk)
            S = X[s:e].astype(np.float32) @ P.T
            S[pool_ids[None, :] == np.arange(s, e)[:, None]] = -9
            m = min(M_CAND, S.shape[1] - 1)
            part = np.argpartition(-S, m - 1, axis=1)[:, :m]
            ps = np.take_along_axis(S, part, 1)
            o = np.argsort(-ps, axis=1)
            part = np.take_along_axis(part, o, 1)
            out = np.full((e - s, M_CAND), -1, dtype=np.int32)
            out[:, :m] = pool_ids[part]
            nbr[s:e] = out
        if c % 500 == 0:
            log(f"  candidates: cluster {c}/{K}")
    nbr.flush()
    return nbr


def _nnd_round(X, nbr_in, nbr_out, N, k1=16, k2=16, B=600):
    for s0 in range(0, N, B):
        e = min(N, s0 + B)
        b = e - s0
        nb = np.asarray(nbr_in[s0:e])
        first = nb[:, :k1]
        cand = np.asarray(nbr_in[np.where(first >= 0, first, 0).ravel()])[:, :k2].reshape(b, -1)
        cand = np.concatenate([cand, nb], axis=1)
        valid = cand >= 0
        Xc = X[np.where(valid, cand, 0)].astype(np.float32)
        S = np.einsum("bcd,bd->bc", Xc, X[s0:e].astype(np.float32))
        S[~valid] = -9
        S[cand == np.arange(s0, e)[:, None]] = -9
        o = np.argsort(cand, axis=1)
        cs = np.take_along_axis(cand, o, 1)
        ss = np.take_along_axis(S, o, 1)
        dup = np.zeros_like(cs, dtype=bool)
        dup[:, 1:] = cs[:, 1:] == cs[:, :-1]
        ss[dup] = -9
        top = np.argpartition(-ss, M_CAND - 1, axis=1)[:, :M_CAND]
        ts = np.take_along_axis(ss, top, 1)
        tc = np.take_along_axis(cs, top, 1)
        o2 = np.argsort(-ts, axis=1)
        tc = np.take_along_axis(tc, o2, 1)
        ts = np.take_along_axis(ts, o2, 1)
        tc[ts <= -9] = -1
        nbr_out[s0:e] = tc.astype(np.int32)


def _prune(X, nbr_in, out_path, N, alpha=1.0, B=2000):
    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int32, shape=(N, R_FWD))
    for s0 in range(0, N, B):
        e = min(N, s0 + B)
        b = e - s0
        nb = np.asarray(nbr_in[s0:e])
        valid = nb >= 0
        V = X[np.where(valid, nb, 0)].astype(np.float32)
        sq = np.einsum("bmd,bd->bm", V, X[s0:e].astype(np.float32))
        P = np.einsum("bmd,bnd->bmn", V, V)
        keep = np.zeros((b, M_CAND), dtype=bool)
        cnt = np.zeros(b, dtype=np.int32)
        for j in range(M_CAND):
            ok = valid[:, j] & (cnt < R_FWD)
            if j > 0:
                dom = (keep[:, :j] & (P[:, :j, j] > sq[:, j:j + 1] * alpha)).any(axis=1)
                ok &= ~dom
            keep[:, j] = ok
            cnt += ok
        key = np.where(keep, 0, np.where(valid, 1, 2)) * M_CAND + np.arange(M_CAND)[None, :]
        o = np.argsort(key, axis=1)[:, :R_FWD]
        sel = np.take_along_axis(nb, o, 1)
        selkey = np.take_along_axis(np.where(keep, 0, np.where(valid, 1, 2)), o, 1)
        sel[selkey == 2] = -1
        out[s0:e] = sel
    out.flush()
    return out


def _add_reverse(fwd, final_path, N, log, chunk=500_000):
    out = np.lib.format.open_memmap(final_path, mode="w+", dtype=np.uint32, shape=(N, R_MAX))
    n_rev = R_MAX - R_FWD // 2          # reverse slots considered per node
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        srcs, dsts = [], []
        for s0 in range(0, N, 2_000_000):
            e = min(N, s0 + 2_000_000)
            blk = np.asarray(fwd[s0:e])
            r, c = np.nonzero((blk >= lo) & (blk < hi))
            srcs.append((r + s0).astype(np.int32))
            dsts.append(blk[r, c].astype(np.int32))
        src = np.concatenate(srcs)
        dst = np.concatenate(dsts)
        o = np.argsort(dst, kind="stable")
        dst = dst[o]
        src = src[o]
        starts = np.searchsorted(dst, np.arange(lo, hi + 1))
        pos = np.arange(len(dst)) - starts[dst - lo]
        m = pos < n_rev
        rev = np.full((hi - lo, n_rev), -1, dtype=np.int32)
        rev[dst[m] - lo, pos[m]] = src[m]
        cand = np.concatenate([np.asarray(fwd[lo:hi]), rev], axis=1)       # forward first
        b, W = cand.shape
        o = np.argsort(cand, axis=1, kind="stable")
        cs = np.take_along_axis(cand, o, 1)
        dup = np.zeros_like(cs, dtype=bool)
        dup[:, 1:] = (cs[:, 1:] == cs[:, :-1]) & (cs[:, 1:] >= 0)
        inv = np.empty_like(o)
        np.put_along_axis(inv, o, np.arange(W)[None, :].repeat(b, 0), 1)
        dupmask = np.take_along_axis(dup, inv, 1)
        cand[dupmask] = -1
        key = (cand < 0).astype(np.int32) * W + np.arange(W)[None, :]
        o2 = np.argsort(key, axis=1)[:, :R_MAX]
        res = np.take_along_axis(cand, o2, 1)
        res_u = res.astype(np.int64)
        res_u[res < 0] = int(G_EMPTY)
        out[lo:hi] = res_u.astype(np.uint32)
        if (lo // chunk) % 10 == 0:
            log(f"  reverse merge {hi}/{N}")
    out.flush()
    return out


def _entry(X, N, rng, log):
    G, S = ENTRY_G, ENTRY_S
    n_samp = min(N, 300_000)
    idx = np.sort(rng.choice(N, size=n_samp, replace=False))
    samp = X[idx].astype(np.float32)
    G = min(G, max(2, n_samp // 50))
    C1, lab1 = kmeans2(samp, G, iter=10, seed=1, spherical=True)
    C2 = np.zeros((G * S, DIMENSION), dtype=np.float32)
    for g in range(G):
        pts = samp[lab1 == g]
        if len(pts) < S:
            pts = np.concatenate([pts, samp[rng.choice(len(samp), S, replace=False)]])
        c, _ = kmeans2(pts, S, iter=8, seed=2 + g, spherical=True)
        C2[g * S:(g + 1) * S] = c
    # seed node = global nearest row to each level-2 centroid
    best = np.full(G * S, -1, dtype=np.int64)
    bests = np.full(G * S, -9, dtype=np.float32)
    for s in range(0, N, BATCH):
        e = min(N, s + BATCH)
        sc = C2 @ X[s:e].astype(np.float32).T
        j = np.argmax(sc, axis=1)
        v = sc[np.arange(len(C2)), j]
        upd = v > bests
        best[upd] = j[upd] + s
        bests[upd] = v[upd]
    return C1.astype(np.float32), C2, best.astype(np.uint32), G, S


def build_graph_index(db, log=None):
    log = log or step_logger("graph-build")
    N = db._get_num_records()
    mm = np.memmap(db.db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
    rng = np.random.default_rng(12345)
    tmp = os.path.join(os.path.dirname(db.g_meta_path), "_build_tmp")
    os.makedirs(tmp, exist_ok=True)

    C, order, lab_sorted, samp = _cluster_and_order(mm, N, log, rng)
    log("rows ordered by cluster")
    X = _write_sorted_f16(mm, order, os.path.join(tmp, "x16.npy"), N)
    log("sorted fp16 copy written")

    # per-dimension int8 scales from the sample
    scales = (np.percentile(np.abs(samp), 99.99, axis=0) / 127.0).astype(np.float32)
    scales = np.maximum(scales, 1e-6)
    del samp

    nbr0 = _knn_candidates(X, lab_sorted, C, os.path.join(tmp, "nbr0.npy"), N, log)
    log("candidate lists done")
    nbr_a, nbr_b = nbr0, np.lib.format.open_memmap(os.path.join(tmp, "nbr1.npy"), mode="w+", dtype=np.int32, shape=(N, M_CAND))
    for r in range(NND_ROUNDS):
        _nnd_round(X, nbr_a, nbr_b, N)
        nbr_a, nbr_b = nbr_b, nbr_a
        log(f"nn-descent round {r + 1}/{NND_ROUNDS}")
    fwd = _prune(X, nbr_a, os.path.join(tmp, "fwd.npy"), N)
    log("diversified forward edges done")
    del nbr_a, nbr_b, nbr0
    final = _add_reverse(fwd, os.path.join(tmp, "nbr_final.npy"), N, log)

    # ---- write the final index files ---------------------------------
    with open(db.g_nbr_path, "wb") as f:
        for s in range(0, N, BATCH):
            f.write(np.ascontiguousarray(final[s:s + BATCH]).tobytes())
    with open(db.g_vec8_path, "wb") as f:
        for s in range(0, N, BATCH):
            blk = X[s:s + BATCH].astype(np.float32)
            f.write(np.clip(np.rint(blk / scales), -127, 127).astype(np.int8).tobytes())
    order.astype(np.uint32).tofile(db.g_ids_path)
    log("graph / int8 / id files written")

    C1, C2, seeds, G, S = _entry(X, N, rng, log)
    e_scale = float(max(np.abs(C1).max(), np.abs(C2).max()) / 127.0)
    np.clip(np.rint(C1 / e_scale), -127, 127).astype(np.int8).tofile(db.g_entry1_path)
    np.clip(np.rint(C2 / e_scale), -127, 127).astype(np.int8).tofile(db.g_entry2_path)
    seeds.astype(np.uint32).tofile(db.g_seed_path)
    with open(db.g_meta_path, "wb") as f:
        f.write(scales.astype(np.float32).tobytes())
        f.write(np.float32(e_scale).tobytes())
        f.write(np.array([N, R_MAX, G, S], dtype=np.uint32).tobytes())
    del X, final, fwd
    gc.collect()
    shutil.rmtree(tmp, ignore_errors=True)
    log("graph index complete")
