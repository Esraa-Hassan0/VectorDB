"""Offline build of the Sign-FWHT int4 navigation graph index.

Steps (all streaming; peak RAM stays ~2-3 GB even for 20M rows):
  1. two-level spherical k-means on a sample -> G super-groups x S child
     clusters (160 x 80 = 12,800 clusters for 20M); rows are renumbered cluster
     by cluster so neighbouring rows sit close on disk
  2. global-mean centering + sign-FWHT + 16-level Lloyd-Max 4-bit scalar
     quantizer (32 B/row) with empirical sigma calibration
  3. candidate kNN: every row is compared (BLAS) against POOL_CLUSTERS nearest
     clusters
  4. NN-descent refinement with unique-ID deduplication & BLAS SGEMM
  5. multi-scale bridge injection (medium + far cluster reps) + Vamana
     alpha-RNG diversification down to R_FWD edges
  6. strided reverse-edge merge (undirected links) up to R_MAX edges
  7. packed int4 vectors, int4 two-level entry centroids & seeds, metadata
"""

from __future__ import annotations

import gc
import os
import shutil

import numpy as np

from .config import (
    DIMENSION,
    G_EMPTY,
    G_INT4_LEVELS,
)
from .progress import step_logger

CLUSTER_ROWS = 1600     # target rows per build cluster on smaller DBs
POOL_CLUSTERS = 24      # candidate pool = this many nearest clusters (incl. own)
M_CAND = 64             # refined kNN candidates kept per row before bridge merge
M_BRIDGE = 16           # medium + far cluster bridge candidates injected per row
R_FWD = 24              # diversified forward edges
R_MAX = 32              # final degree incl. reverse edges
ALPHA_RNG = 1.25        # Vamana alpha-RNG parameter (>1 keeps diverse bridges)
NND_ROUNDS = 4
ENTRY_G = 160
ENTRY_S = 80
BATCH = 100_000


def _norm_rows(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def _kmeans_spherical(data: np.ndarray, k: int, n_iter: int = 8, seed: int = 0) -> np.ndarray:
    """Fast spherical k-means using per-column bincount instead of np.add.at."""
    X = np.ascontiguousarray(data, dtype=np.float32)
    n, d = X.shape
    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=(n < k))
    centroids = _norm_rows(X[init_idx].copy())
    chunk_size = int(max(1_000, min(25_000, 50_000_000 // max(1, k))))

    for it in range(n_iter):
        new_sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            xb = X[start:end]
            lbl = np.argmax(xb @ centroids.T, axis=1)
            counts += np.bincount(lbl, minlength=k)
            for col in range(d):
                new_sums[:, col] += np.bincount(lbl, weights=xb[:, col], minlength=k)

        non_empty = counts > 0
        centroids[non_empty] = (
            new_sums[non_empty] / counts[non_empty, None]
        ).astype(np.float32)
        if it < n_iter - 1 and not np.all(non_empty):
            empty_ids = np.flatnonzero(~non_empty)
            repl = rng.choice(n, size=len(empty_ids), replace=True)
            centroids[empty_ids] = X[repl]
        centroids = _norm_rows(centroids)
    return centroids


def _fwht_apply(x: np.ndarray, signs: np.ndarray) -> np.ndarray:
    """Apply +-1 sign flips followed by normalized Walsh-Hadamard transform."""
    y = np.asarray(x, dtype=np.float32) * signs
    orig_shape = y.shape
    d = orig_shape[-1]
    h = 1
    while h < d:
        y = y.reshape(*orig_shape[:-1], d // (2 * h), 2, h)
        a = y[..., 0, :]
        b = y[..., 1, :]
        y = np.stack((a + b, a - b), axis=-2).reshape(orig_shape)
        h *= 2
    return y / np.sqrt(float(d))


def _fit_int4_quantizer(samp: np.ndarray, rng, log):
    """Fit global mean, sign-FWHT rotation, 16-level Lloyd-Max quantizer, and sigma."""
    mu = samp.mean(axis=0).astype(np.float32)
    samp_c = samp - mu
    signs = rng.choice([-1, 1], size=DIMENSION).astype(np.int8)
    signs_f = signs.astype(np.float32)

    m_fit = min(len(samp_c), 100_000)
    Z_sub = _fwht_apply(samp_c[:m_fit], signs_f)
    sigma_z = max(1e-6, float(np.sqrt(np.mean(Z_sub * Z_sub))))
    flat = (Z_sub / sigma_z).ravel()

    levels_std = np.linspace(-2.55, 2.55, G_INT4_LEVELS, dtype=np.float32)
    for _ in range(20):
        bounds = 0.5 * (levels_std[:-1] + levels_std[1:])
        idx = np.searchsorted(bounds, flat)
        sums = np.bincount(idx, weights=flat, minlength=G_INT4_LEVELS)
        cnts = np.bincount(idx, minlength=G_INT4_LEVELS)
        ok = cnts > 0
        levels_std[ok] = (sums[ok] / cnts[ok]).astype(np.float32)

    levels = (levels_std * sigma_z).astype(np.float32)
    bounds = (0.5 * (levels[:-1] + levels[1:])).astype(np.float32)

    # Calibrate empirical dot-product error std for exact re-rank band
    n_q = min(500, len(samp) // 4)
    n_x = min(3500, len(samp) - n_q)
    if n_q >= 16 and n_x >= 16:
        Q_v = samp[:n_q]
        X_v = samp[n_q:n_q + n_x]
        exact = Q_v @ X_v.T
        codes_v = np.searchsorted(bounds, _fwht_apply(X_v - mu, signs_f))
        Z_hat = levels[codes_v]
        approx = (_fwht_apply(Q_v, signs_f) @ Z_hat.T) + (Q_v @ mu)[:, None]
        sigma = max(0.01, float(np.std(approx - exact)))
    else:
        sigma = 0.015

    log(f"int4 quantizer calibrated: sigma_z={sigma_z:.4f}, dot_sigma={sigma:.4f}")
    return signs, signs_f, mu, levels, bounds, sigma


def _cluster_and_order(mm: np.ndarray, N: int, log, rng):
    """Two-level spherical clustering producing (G*S) balanced clusters + entry hierarchy."""
    if N >= 1_000_000:
        G, S = ENTRY_G, ENTRY_S
    else:
        k_tgt = max(8, min(N // 16, N // CLUSTER_ROWS))
        G = max(2, min(ENTRY_G, int(round(np.sqrt(k_tgt * 2)))))
        S = max(2, min(ENTRY_S, k_tgt // G))
    K = G * S

    n_samp = int(min(N, max(45 * K, 150_000), 600_000))
    idx = np.sort(rng.choice(N, size=n_samp, replace=False))
    samp = _norm_rows(mm[idx])
    log(f"2-level k-means: G={G} x S={S} (K={K}), sample={n_samp}")

    C1 = _kmeans_spherical(samp, G, n_iter=12, seed=1)
    l1 = np.argmax(samp @ C1.T, axis=1)
    C2 = np.zeros((K, DIMENSION), dtype=np.float32)
    for g in range(G):
        pts = samp[l1 == g]
        if len(pts) < S * 2:
            extra = samp[rng.choice(len(samp), size=min(len(samp), S * 4), replace=False)]
            pts = np.concatenate([pts, extra]) if len(pts) else extra
        C2[g * S:(g + 1) * S] = _kmeans_spherical(pts, S, n_iter=10, seed=2 + g)

    # Re-align super centroids to child means so entry routing matches child clusters
    C1 = _norm_rows(C2.reshape(G, S, DIMENSION).mean(axis=1))

    # Fast hierarchical assignment: score G supers -> pick top n_probe_g -> score n_probe_g * S children
    n_probe_g = min(G, 10)
    C2_grp = C2.reshape(G, S, DIMENSION)
    labels = np.empty(N, dtype=np.int32)
    step = 50_000
    for s in range(0, N, step):
        e = min(N, s + step)
        xb = _norm_rows(mm[s:e])
        if n_probe_g == G:
            labels[s:e] = np.argmax(xb @ C2.T, axis=1)
        else:
            s_sup = xb @ C1.T
            top_g = np.argpartition(-s_sup, n_probe_g - 1, axis=1)[:, :n_probe_g]
            # (b, n_probe_g, S, D) vs (b, D) -> (b, n_probe_g * S)
            cand_c = C2_grp[top_g].reshape(e - s, n_probe_g * S, DIMENSION)
            sc = (cand_c @ xb[:, :, None])[..., 0]
            j = np.argmax(sc, axis=1)
            g_pick = top_g[np.arange(e - s), j // S]
            labels[s:e] = g_pick * S + (j % S)

    order = np.argsort(labels, kind="stable").astype(np.uint32)
    lab_sorted = labels[order]
    del labels
    return C1, C2, G, S, order, lab_sorted, samp


def _write_sorted_f16(mm: np.ndarray, order: np.ndarray, path: str, N: int):
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(N, DIMENSION))
    for s in range(0, N, 50_000):
        e = min(N, s + 50_000)
        src = order[s:e].astype(np.int64)
        srt = np.argsort(src)
        blk = np.empty((e - s, DIMENSION), dtype=np.float32)
        blk[srt] = mm[src[srt]]
        out[s:e] = _norm_rows(blk).astype(np.float16)
    out.flush()
    return out


def _knn_candidates(X, lab_sorted, C2, nbr_path: str, N: int, log):
    K = len(C2)
    starts = np.searchsorted(lab_sorted, np.arange(K + 1))
    T = min(POOL_CLUSTERS, K)
    near = np.empty((K, T), dtype=np.int64)
    n_mid = min(128, max(0, K - T))
    mid_clusters = np.empty((K, max(1, n_mid)), dtype=np.int32)

    for s in range(0, K, 1000):
        e = min(K, s + 1000)
        sc = C2[s:e] @ C2.T
        sc[np.arange(e - s), np.arange(s, e)] = 2.0
        o = np.argsort(-sc, axis=1)
        near[s:e] = o[:, :T]
        if n_mid > 0:
            mid_clusters[s:e] = o[:, T:T + n_mid].astype(np.int32)
        else:
            mid_clusters[s:e] = 0

    nbr = np.lib.format.open_memmap(nbr_path, mode="w+", dtype=np.int32, shape=(N, M_CAND))
    for c in range(K):
        a, b = int(starts[c]), int(starts[c + 1])
        if b == a:
            continue
        near_c = np.sort(near[c])
        pool_slices = [np.arange(starts[j], starts[j + 1], dtype=np.int32) for j in near_c]
        pool_ids = np.concatenate(pool_slices)
        P = np.concatenate([X[starts[j]:starts[j + 1]] for j in near_c]).astype(np.float32)
        own_pos = int(np.searchsorted(near_c, c))
        own_off = int(sum(starts[near_c[i] + 1] - starts[near_c[i]] for i in range(own_pos)))

        m = min(M_CAND, len(pool_ids) - 1)
        if m <= 0:
            nbr[a:b] = -1
            continue

        blk = int(max(50, min(600, 40_000_000 // max(1, len(pool_ids)))))
        for s in range(a, b, blk):
            e = min(b, s + blk)
            rows_n = e - s
            S_mat = X[s:e].astype(np.float32) @ P.T
            diag_cols = own_off + (s - a) + np.arange(rows_n)
            S_mat[np.arange(rows_n), diag_cols] = -9.0

            part = np.argpartition(-S_mat, m - 1, axis=1)[:, :m]
            ps = np.take_along_axis(S_mat, part, 1)
            o = np.argsort(-ps, axis=1)
            part = np.take_along_axis(part, o, 1)
            out = np.full((rows_n, M_CAND), -1, dtype=np.int32)
            out[:, :m] = pool_ids[part]
            nbr[s:e] = out
        if c % 500 == 0:
            log(f"  candidates: cluster {c}/{K}")
    nbr.flush()
    return nbr, starts, mid_clusters


def _nnd_round(X, nbr_in, nbr_out, N: int, k1: int = 12, k2: int = 14, B: int = 500):
    for s0 in range(0, N, B):
        e = min(N, s0 + B)
        b = e - s0
        nb = np.asarray(nbr_in[s0:e])
        first = nb[:, :k1]
        f_valid = first >= 0
        f_vals = first[f_valid]
        if len(f_vals):
            u_f, inv_f = np.unique(f_vals, return_inverse=True)
            f_nbrs_u = np.asarray(nbr_in[u_f])[:, :k2]
            f_nbrs = np.full((b, k1, k2), -1, dtype=np.int32)
            f_nbrs[f_valid] = f_nbrs_u[inv_f]
            cand = np.concatenate([f_nbrs.reshape(b, k1 * k2), nb], axis=1)
        else:
            cand = nb.copy()

        valid = cand >= 0
        S_mat = np.full(cand.shape, -9.0, dtype=np.float32)
        c_vals = cand[valid]
        if len(c_vals):
            u_c, inv_c = np.unique(c_vals, return_inverse=True)
            U = X[u_c].astype(np.float32)
            X_b = X[s0:e].astype(np.float32)
            row_idx = np.repeat(np.arange(b), valid.sum(axis=1))
            if len(u_c) <= 10_000:
                S_u = X_b @ U.T
                S_mat[valid] = S_u[row_idx, inv_c]
            else:
                S_mat[valid] = np.sum(U[inv_c] * X_b[row_idx], axis=1)

        S_mat[cand == np.arange(s0, e)[:, None]] = -9.0
        o = np.argsort(cand, axis=1)
        cs = np.take_along_axis(cand, o, 1)
        ss = np.take_along_axis(S_mat, o, 1)
        dup = np.zeros_like(cs, dtype=bool)
        dup[:, 1:] = cs[:, 1:] == cs[:, :-1]
        ss[dup] = -9.0

        m_keep = min(M_CAND, cand.shape[1])
        top = np.argpartition(-ss, m_keep - 1, axis=1)[:, :m_keep]
        ts = np.take_along_axis(ss, top, 1)
        tc = np.take_along_axis(cs, top, 1)
        o2 = np.argsort(-ts, axis=1)
        tc = np.take_along_axis(tc, o2, 1)
        ts = np.take_along_axis(ts, o2, 1)
        tc[ts <= -9.0] = -1
        if m_keep < M_CAND:
            pad = np.full((b, M_CAND), -1, dtype=np.int32)
            pad[:, :m_keep] = tc
            nbr_out[s0:e] = pad
        else:
            nbr_out[s0:e] = tc.astype(np.int32)


def _prune_with_bridges(
    X, nbr_in, out_path: str, starts: np.ndarray, mid_clusters: np.ndarray,
    N: int, rng, log, alpha: float = ALPHA_RNG, B: int = 800,
):
    """Inject medium+far cluster bridge candidates and run Vamana alpha-RNG pruning."""
    K = len(starts) - 1
    rep = np.full((K, 8), -1, dtype=np.int32)
    for c in range(K):
        a, b = int(starts[c]), int(starts[c + 1])
        if b > a:
            pick = np.linspace(a, b - 1, min(8, b - a), dtype=np.int32)
            rep[c, :len(pick)] = pick
    all_reps = rep[rep >= 0]

    out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.int32, shape=(N, R_FWD))
    inv_a2 = 1.0 / (alpha * alpha)
    W_tot = M_CAND + M_BRIDGE
    n_mid_br = 12
    n_far_br = M_BRIDGE - n_mid_br

    for c in range(K):
        ca, cb = int(starts[c]), int(starts[c + 1])
        if cb == ca:
            continue
        m_pool = rep[mid_clusters[c]].ravel()
        m_pool = m_pool[m_pool >= 0]
        if len(m_pool) == 0:
            m_pool = all_reps

        for s0 in range(ca, cb, B):
            e = min(cb, s0 + B)
            b = e - s0
            nb_knn = np.asarray(nbr_in[s0:e])
            m_br = rng.choice(m_pool, size=(b, n_mid_br), replace=True).astype(np.int32)
            f_br = rng.choice(all_reps, size=(b, n_far_br), replace=True).astype(np.int32)
            cand = np.concatenate([nb_knn, m_br, f_br], axis=1)

            valid = cand >= 0
            S_mat = np.full(cand.shape, -9.0, dtype=np.float32)
            v_vals = cand[valid]
            X_b = X[s0:e].astype(np.float32)
            if len(v_vals):
                u_nb, inv = np.unique(v_vals, return_inverse=True)
                U = X[u_nb].astype(np.float32)
                row_idx = np.repeat(np.arange(b), valid.sum(axis=1))
                S_mat[valid] = np.sum(U[inv] * X_b[row_idx], axis=1)

            S_mat[cand == np.arange(s0, e)[:, None]] = -9.0
            # Deduplicate IDs before sorting by similarity descending
            o_id = np.argsort(cand, axis=1)
            cs_id = np.take_along_axis(cand, o_id, 1)
            ss_id = np.take_along_axis(S_mat, o_id, 1)
            dup = np.zeros_like(cs_id, dtype=bool)
            dup[:, 1:] = cs_id[:, 1:] == cs_id[:, :-1]
            ss_id[dup] = -9.0

            o_sim = np.argsort(-ss_id, axis=1)
            cand_sorted = np.take_along_axis(cs_id, o_sim, 1)
            sq = np.take_along_axis(ss_id, o_sim, 1)
            valid2 = sq > -9.0
            cand_sorted[~valid2] = -1

            V = np.zeros((b, W_tot, DIMENSION), dtype=np.float32)
            v2_vals = cand_sorted[valid2]
            if len(v2_vals):
                u2, inv2 = np.unique(v2_vals, return_inverse=True)
                V[valid2] = X[u2].astype(np.float32)[inv2]

            P = V @ V.swapaxes(1, 2)
            keep = np.zeros((b, W_tot), dtype=bool)
            cnt = np.zeros(b, dtype=np.int32)
            for j in range(W_tot):
                ok = valid2[:, j] & (cnt < R_FWD)
                if j > 0:
                    thresh = 1.0 - (1.0 - sq[:, j:j + 1]) * inv_a2
                    dom = (keep[:, :j] & (P[:, :j, j] > thresh)).any(axis=1)
                    ok &= ~dom
                keep[:, j] = ok
                cnt += ok

            key = np.where(keep, 0, np.where(valid2, 1, 2)) * W_tot + np.arange(W_tot)[None, :]
            o = np.argsort(key, axis=1)[:, :R_FWD]
            sel = np.take_along_axis(cand_sorted, o, 1)
            selkey = np.take_along_axis(np.where(keep, 0, np.where(valid2, 1, 2)), o, 1)
            sel[selkey == 2] = -1
            out[s0:e] = sel
        if c % 1000 == 0:
            log(f"  prune+bridges: cluster {c}/{K}")
    out.flush()
    return out


def _add_reverse(fwd, final_path: str, N: int, log, chunk: int = 2_000_000):
    out = np.lib.format.open_memmap(final_path, mode="w+", dtype=np.uint32, shape=(N, R_MAX))
    n_rev = R_MAX - R_FWD // 2
    for lo in range(0, N, chunk):
        hi = min(N, lo + chunk)
        srcs, dsts = [], []
        for s0 in range(0, N, 2_000_000):
            e = min(N, s0 + 2_000_000)
            blk = np.asarray(fwd[s0:e])
            r, c = np.nonzero((blk >= lo) & (blk < hi))
            if len(r):
                srcs.append((r + s0).astype(np.int32))
                dsts.append(blk[r, c].astype(np.int32))
        if srcs:
            src = np.concatenate(srcs)
            dst = np.concatenate(dsts)
            o = np.argsort(dst, kind="stable")
            dst = dst[o]
            src = src[o]
            starts = np.searchsorted(dst, np.arange(lo, hi + 1))
            pos = np.arange(len(dst)) - starts[dst - lo]
            deg_in = np.diff(starts)[dst - lo]
            stride = np.maximum(1, deg_in // n_rev)
            m = (pos % stride == 0) & ((pos // stride) < n_rev)
            rev = np.full((hi - lo, n_rev), -1, dtype=np.int32)
            rev[dst[m] - lo, pos[m] // stride[m]] = src[m]
        else:
            rev = np.full((hi - lo, n_rev), -1, dtype=np.int32)

        cand = np.concatenate([np.asarray(fwd[lo:hi]), rev], axis=1)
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
        log(f"  reverse merge {hi}/{N}")
    out.flush()
    return out


def _compute_seeds(X, C2: np.ndarray, starts: np.ndarray) -> np.ndarray:
    """One linear scan over cluster-sorted X to pick each cell's medoid seed node."""
    K = len(C2)
    seeds = np.zeros(K, dtype=np.uint32)
    for c in range(K):
        a, b = int(starts[c]), int(starts[c + 1])
        if b > a:
            sc = X[a:b].astype(np.float32) @ C2[c]
            seeds[c] = np.uint32(a + int(np.argmax(sc)))
    return seeds


def _encode_int4(vecs: np.ndarray, mu: np.ndarray, signs_f: np.ndarray, bounds: np.ndarray) -> np.ndarray:
    Z = _fwht_apply(np.asarray(vecs, dtype=np.float32) - mu, signs_f)
    codes = np.searchsorted(bounds, Z).astype(np.uint8)
    return (codes[:, 0::2] | (codes[:, 1::2] << 4)).astype(np.uint8)


def build_graph_index(db, log=None):
    log = log or step_logger("graph-build")
    N = db._get_num_records()
    mm = np.memmap(db.db_path, dtype=np.float32, mode="r", shape=(N, DIMENSION))
    rng = np.random.default_rng(12345)
    tmp = os.path.join(os.path.dirname(db.g_meta_path), "_build_tmp")
    os.makedirs(tmp, exist_ok=True)

    for attr in ("g_vec8_path", "g_entry1_v1_path", "g_entry2_v1_path"):
        p = getattr(db, attr, None)
        if p and os.path.exists(p):
            os.remove(p)
    if os.path.exists(db.g_meta_path):
        os.remove(db.g_meta_path)

    C1, C2, G, S, order, lab_sorted, samp = _cluster_and_order(mm, N, log, rng)
    log("rows ordered by 2-level clusters")
    X = _write_sorted_f16(mm, order, os.path.join(tmp, "x16.npy"), N)
    log("sorted fp16 copy written")

    signs, signs_f, mu, levels, bounds, sigma = _fit_int4_quantizer(samp, rng, log)
    del samp
    gc.collect()

    nbr0, starts, mid_clusters = _knn_candidates(
        X, lab_sorted, C2, os.path.join(tmp, "nbr0.npy"), N, log
    )
    del lab_sorted
    gc.collect()
    log("candidate lists done")

    nbr_a = nbr0
    nbr_b = np.lib.format.open_memmap(
        os.path.join(tmp, "nbr1.npy"), mode="w+", dtype=np.int32, shape=(N, M_CAND)
    )
    for r in range(NND_ROUNDS):
        _nnd_round(X, nbr_a, nbr_b, N)
        nbr_a, nbr_b = nbr_b, nbr_a
        log(f"nn-descent round {r + 1}/{NND_ROUNDS}")

    fwd = _prune_with_bridges(
        X, nbr_a, os.path.join(tmp, "fwd.npy"), starts, mid_clusters, N, rng, log
    )
    log("diversified forward + bridge edges done")
    del nbr_a, nbr_b, nbr0, mid_clusters
    gc.collect()

    final = _add_reverse(fwd, os.path.join(tmp, "nbr_final.npy"), N, log)
    del fwd
    gc.collect()

    with open(db.g_nbr_path, "wb") as f:
        for s in range(0, N, BATCH):
            f.write(np.ascontiguousarray(final[s:s + BATCH]).tobytes())
    del final
    gc.collect()

    with open(db.g_vec4_path, "wb") as f:
        for s in range(0, N, BATCH):
            f.write(_encode_int4(X[s:s + BATCH], mu, signs_f, bounds).tobytes())

    order.astype(np.uint32).tofile(db.g_ids_path)
    log("graph / int4 / id files written")

    seeds = _compute_seeds(X, C2, starts)
    e_scale = 1.0
    _encode_int4(C1, mu, signs_f, bounds).tofile(db.g_entry1_path)
    _encode_int4(C2, mu, signs_f, bounds).tofile(db.g_entry2_path)
    seeds.astype(np.uint32).tofile(db.g_seed_path)

    with open(db.g_meta_path, "wb") as f:
        f.write(signs.astype(np.int8).tobytes())
        f.write(mu.astype(np.float32).tobytes())
        f.write(levels.astype(np.float32).tobytes())
        f.write(np.array([e_scale, sigma], dtype=np.float32).tobytes())
        f.write(np.array([N, R_MAX, G, S], dtype=np.uint32).tobytes())

    del X
    gc.collect()
    shutil.rmtree(tmp, ignore_errors=True)
    log("graph index complete")
