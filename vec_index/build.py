"""Offline index construction.

Changes vs. the original build (see notes at each marker):
  [FIX-1] OPQ is trained on a SHUFFLED sample (it used the first 200k rows of an
          index-sorted sample = the first ~1.3M rows of an alphabetically sorted file).
  [FIX-2] The residual-PQ sample is drawn uniformly from every build batch (it used the
          first 1,000,000 rows of the file).
  [OPT-1] The PQ codebook is stored as float16 (halves the per-query codebook read);
          codes are produced with the float16-rounded codebook so storage == training.
  [FIX-3] Small-DB cluster counts scale like the 20M configuration (~610 rows/list),
          and the index directory is created if missing.
An optional ``db._cfg`` dict overrides sizes for scaled-down experiments."""

from __future__ import annotations
import os
import numpy as np
from scipy.cluster.vq import kmeans2
from .config import (
    BUILD_BATCH_SIZE,
    CHILD_DTYPE,
    DIMENSION,
    M_SUBSPACES,
    OPQ_ITERS,
    OPQ_KMEANS_ITERS,
    OPQ_SAMPLE_ROWS,
    RES_SAMPLE_ROWS,
    PQ_CODE_BYTES,
    PQ_CODEBOOK_SIZE,
    SUB_DIM,
)


def train_opq(
    sample_vectors,
    num_subspaces=16,
    K=256,
    opq_iters=10,
    init_rotation=None,
    seed=42,
    kmeans_iters=15,
):
    D = sample_vectors.shape[1]
    d_sub = D // num_subspaces
    X = np.ascontiguousarray(sample_vectors, dtype=np.float32)
    R = (
        np.eye(D, dtype=np.float32)
        if init_rotation is None
        else np.asarray(init_rotation, dtype=np.float32)
    )
    X_proj = X @ R
    codebooks = np.zeros((num_subspaces, K, d_sub), dtype=np.float32)
    for _ in range(opq_iters):
        X_quantized = np.empty_like(X_proj)
        for m in range(num_subspaces):
            sl = slice(m * d_sub, (m + 1) * d_sub)
            centroids, labels = kmeans2(
                X_proj[:, sl], K, minit="points", iter=kmeans_iters, seed=seed + m
            )
            codebooks[m] = centroids
            X_quantized[:, sl] = centroids[labels]
        U, _, Vt = np.linalg.svd(X.T @ X_quantized, full_matrices=False)
        R = (U @ Vt).astype(np.float32)
        X_proj = X @ R
    return R, codebooks


def build_index(db):
    cfg = getattr(db, "_cfg", {})
    num_records = db._get_num_records()
    rng = np.random.default_rng(42)
    if num_records >= 10_000_000:
        K1, K2 = 256, 128
        sample_size = 3_000_000
    else:
        # [FIX-3] keep ~610 rows per list and K1 = 2*K2, exactly like 256 x 128 at 20M rows.
        K2 = max(2, int(round((num_records / 1220) ** 0.5)))
        K1 = 2 * K2
        sample_size = min(num_records, max(100_000, int(0.15 * num_records)))
    K1, K2 = cfg.get("K1", K1), cfg.get("K2", K2)
    sample_size = cfg.get("sample_size", sample_size)
    opq_rows_cfg = cfg.get("opq_rows", OPQ_SAMPLE_ROWS)
    res_rows_cfg = cfg.get("res_rows", RES_SAMPLE_ROWS)
    K_total = K1 * K2
    sample_idx = np.sort(rng.choice(num_records, size=sample_size, replace=False))
    db_mmap = np.memmap(
        db.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION)
    )
    sample = np.empty((sample_size, DIMENSION), dtype=np.float32)
    for i in range(0, sample_size, 50_000):
        sl = sample_idx[i : i + 50_000]
        sample[i : i + len(sl)] = db_mmap[sl]
    sample /= np.linalg.norm(sample, axis=1, keepdims=True) + 1e-12
    # [FIX-1] sample_idx is sorted, so row i of `sample` is the i-th row of the FILE
    # (alphabetical order). Shuffle so every prefix, e.g. sample[:opq_rows], is uniform.
    sample = sample[rng.permutation(sample_size)]

    cov = np.cov(sample, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx_desc = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx_desc]
    eigenvalues = eigenvalues[idx_desc]
    sub_variances = np.zeros(M_SUBSPACES)
    sub_axes = [[] for _ in range(M_SUBSPACES)]
    for i in range(DIMENSION):
        t = np.argmin(sub_variances)
        sub_axes[t].append(i)
        sub_variances[t] += eigenvalues[i]
    perm = np.concatenate(sub_axes)
    rot_matrix = eigenvectors[:, perm].astype(np.float32)
    opq_rows = min(sample_size, opq_rows_cfg)
    rot_matrix, _ = train_opq(
        sample[:opq_rows],
        num_subspaces=M_SUBSPACES,
        K=PQ_CODEBOOK_SIZE,
        opq_iters=OPQ_ITERS,
        init_rotation=rot_matrix,
        seed=42,
        kmeans_iters=OPQ_KMEANS_ITERS,
    )
    sample = sample @ rot_matrix

    super_c, super_labels = kmeans2(sample, K1, iter=20, minit="points", seed=42)
    super_c = super_c.astype(np.float32)
    super_c /= np.linalg.norm(super_c, axis=1, keepdims=True) + 1e-12
    super_labels = np.argmax(sample @ super_c.T, axis=1)

    child_c = np.empty((K1, K2, DIMENSION), dtype=np.float32)
    for c in range(K1):
        mask = super_labels == c
        cell_vecs = sample[mask]
        if len(cell_vecs) >= K2:
            fc, _ = kmeans2(cell_vecs, K2, iter=15, minit="points", seed=42 + c)
        else:
            fc = sample[rng.choice(len(sample), size=K2, replace=True)].copy()
        fc /= np.linalg.norm(fc, axis=1, keepdims=True) + 1e-12
        child_c[c] = fc

    global_max = max(np.max(np.abs(super_c)), np.max(np.abs(child_c)))
    i8_scale = np.float32(127.0 / global_max)
    super_i8 = np.round(super_c * i8_scale).astype(np.int8)
    child_i8 = np.round(child_c * i8_scale).astype(np.int8)
    os.makedirs(os.path.dirname(db.super_path) or ".", exist_ok=True)
    super_i8.tofile(db.super_path)

    tmp_assign_path = db.db_path + ".tmp_assign"
    tmp_codes_path = db.db_path + ".tmp_codes"
    tmp_vec8_path = db.db_path + ".tmp_vec8"
    assign_mmap = np.memmap(
        tmp_assign_path, dtype=np.int32, mode="w+", shape=(num_records,)
    )
    codes_mmap = np.memmap(
        tmp_codes_path, dtype=np.uint8, mode="w+", shape=(num_records, M_SUBSPACES)
    )
    vec8_mmap = np.memmap(
        tmp_vec8_path, dtype=np.int8, mode="w+", shape=(num_records, DIMENSION)
    )
    list_counts = np.zeros(K_total, dtype=np.int64)
    top_supers = min(3, K1)
    res_sample_size = min(num_records, res_rows_cfg)
    res_sample = np.empty((res_sample_size, DIMENSION), dtype=np.float32)
    res_collected = 0
    child_c_flat = child_c.reshape(K_total, DIMENSION)

    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        vecs = np.array(db_mmap[start:end], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs @ rot_matrix
        s_scores = vecs @ super_c.T
        best_s = np.argpartition(-s_scores, top_supers - 1, axis=1)[:, :top_supers]
        f_ids = np.empty(end - start, dtype=np.int32)
        for i in range(end - start):
            c_idx = best_s[i]
            c_child_idx = (c_idx[:, None] * K2 + np.arange(K2)).flatten()
            best_local = np.argmax(vecs[i] @ child_c_flat[c_child_idx].T)
            f_ids[i] = c_child_idx[best_local]
        assign_mmap[start:end] = f_ids
        list_counts += np.bincount(f_ids, minlength=K_total)
        # [FIX-2] take a uniform random share of EVERY batch (cumulative quota), not the
        # first res_sample_size rows of the file.
        target = int(round(res_sample_size * end / num_records))
        take = min(target - res_collected, len(vecs))
        if take > 0:
            pick = np.sort(rng.choice(len(vecs), size=take, replace=False))
            assigned = (
                child_i8.reshape(K_total, DIMENSION)[f_ids[pick]].astype(np.float32)
                / i8_scale
            )
            res_sample[res_collected : res_collected + take] = vecs[pick] - assigned
            res_collected += take

    # [OPT-2] int8 REFINE file stores the RESIDUAL (x - centroid), not the raw vector: raw
    # vectors share a large common component, so int8 on them wastes its range on the mean and
    # cannot separate close neighbours (measured: top-1600 caught 83% of true NNs vs 100%
    # for the residual). One scale per dimension from the uniform residual sample.
    amax = (
        np.quantile(np.abs(res_sample[:500_000]), 0.9999, axis=0).astype(np.float32)
        + 1e-6
    )
    vec8_scale = (127.0 / amax).astype(np.float32)

    codebook = np.empty((M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM), dtype=np.float32)
    rs = res_sample.reshape(res_sample_size, M_SUBSPACES, SUB_DIM)
    for m in range(M_SUBSPACES):
        cb, _ = kmeans2(
            rs[:, m, :], PQ_CODEBOOK_SIZE, iter=20, minit="points", seed=100 + m
        )
        codebook[m] = cb.astype(np.float32)
    # [OPT-1] store float16; encode with the SAME rounded values the query will read.
    codebook16 = codebook.astype(np.float16)
    codebook = codebook16.astype(np.float32)
    with open(db.rot_cb_path, "wb") as f:
        f.write(rot_matrix.tobytes())
        f.write(i8_scale.tobytes())
        f.write(codebook16.tobytes())
        f.write(vec8_scale.tobytes())
    del res_sample, rs

    cb_norms_sq = np.sum(codebook**2, axis=2)
    child_f32 = child_i8.reshape(K_total, DIMENSION).astype(np.float32) / i8_scale
    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        vecs = np.array(db_mmap[start:end], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs @ rot_matrix
        residuals = vecs - child_f32[assign_mmap[start:end]]
        res_sub = residuals.reshape(end - start, M_SUBSPACES, SUB_DIM)
        batch_codes = np.empty((end - start, M_SUBSPACES), dtype=np.uint8)
        for m in range(M_SUBSPACES):
            dots = res_sub[:, m, :] @ codebook[m].T
            batch_codes[:, m] = np.argmin(
                cb_norms_sq[m][None, :] - 2.0 * dots, axis=1
            ).astype(np.uint8)
        codes_mmap[start:end] = batch_codes
        vec8_mmap[start:end] = np.clip(
            np.rint(residuals * vec8_scale), -127, 127
        ).astype(np.int8)
    assign_mmap.flush()
    codes_mmap.flush()
    vec8_mmap.flush()

    offsets = np.zeros(K_total + 1, dtype=np.int64)
    np.cumsum(list_counts, out=offsets[1:])
    child_meta = np.zeros(K_total, dtype=CHILD_DTYPE)
    child_meta["centroid"] = child_i8.reshape(K_total, DIMENSION)
    child_meta["offset"] = offsets[:-1]
    child_meta["length"] = list_counts
    child_meta.tofile(db.child_path)
    codes_out = np.memmap(
        db.codes_path, dtype=np.uint8, mode="w+", shape=(num_records, M_SUBSPACES)
    )
    ids_out = np.memmap(db.ids_path, dtype=np.uint32, mode="w+", shape=(num_records,))
    vec8_out = np.memmap(
        db.vec8_path, dtype=np.int8, mode="w+", shape=(num_records, DIMENSION)
    )
    cursors = offsets[:-1].copy()
    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        f_ids = np.array(assign_mmap[start:end])
        b_codes = np.array(codes_mmap[start:end])
        b_vec8 = np.array(vec8_mmap[start:end])
        row_ids = np.arange(start, end, dtype=np.uint32)
        order = np.argsort(f_ids, kind="mergesort")
        sorted_f = f_ids[order]
        unique_f, split_idx, counts = np.unique(
            sorted_f, return_index=True, return_counts=True
        )
        for u_f, s_i, cnt in zip(unique_f, split_idx, counts):
            pos = cursors[u_f]
            codes_out[pos : pos + cnt] = b_codes[order[s_i : s_i + cnt]]
            ids_out[pos : pos + cnt] = row_ids[order[s_i : s_i + cnt]]
            vec8_out[pos : pos + cnt] = b_vec8[order[s_i : s_i + cnt]]
            cursors[u_f] += cnt
    codes_out.flush()
    ids_out.flush()
    vec8_out.flush()
    del codes_out, ids_out, vec8_out, assign_mmap, codes_mmap, vec8_mmap, db_mmap
    os.remove(tmp_assign_path)
    os.remove(tmp_codes_path)
    os.remove(tmp_vec8_path)
