from __future__ import annotations

import gc
import os

import numpy as np

from .config import (
    BUILD_BATCH_SIZE,
    CHILD_META_DTYPE,
    DIMENSION,
    M_SUBSPACES,
    OPQ_ITERS,
    OPQ_KMEANS_ITERS,
    OPQ_SAMPLE_ROWS,
    PQ_CODE_BYTES,
    PQ_CODEBOOK_SIZE,
    SUB_DIM,
)
from .progress import step_logger


def kmeans2(
    data: np.ndarray,
    k: int,
    iter: int = 10,
    minit: str = "points",
    seed: int | None = None,
    spherical: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Pure-NumPy Lloyd's k-means with bounded chunk memory.

    When ``spherical=True``, centroids are L2-normalized after every update so
    the objective directly maximizes cosine similarity.
    """
    X = np.ascontiguousarray(data, dtype=np.float32)
    n, d = X.shape
    rng = np.random.default_rng(seed)

    replace = n < k
    init_idx = rng.choice(n, size=k, replace=replace)
    centroids = X[init_idx].copy()
    if spherical:
        centroids /= np.linalg.norm(centroids, axis=1, keepdims=True) + 1e-12

    labels = np.empty(n, dtype=np.int32)
    chunk_size = 50_000

    for _ in range(iter):
        c_norms_sq = np.einsum("ij,ij->i", centroids, centroids)
        new_sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)

        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            xb = X[start:end]
            if spherical:
                lbl = np.argmax(xb @ centroids.T, axis=1).astype(np.int32)
            else:
                scores = c_norms_sq[None, :] - 2.0 * (xb @ centroids.T)
                lbl = np.argmin(scores, axis=1).astype(np.int32)
            labels[start:end] = lbl

            np.add.at(new_sums, lbl, xb)
            counts += np.bincount(lbl, minlength=k)

        non_empty = counts > 0
        centroids[non_empty] = (new_sums[non_empty] / counts[non_empty, None]).astype(
            np.float32
        )
        if spherical:
            centroids[non_empty] /= (
                np.linalg.norm(centroids[non_empty], axis=1, keepdims=True) + 1e-12
            )

    return centroids, labels


def pack_4bit_nibbles(vals: np.ndarray) -> np.ndarray:
    """Pack an array of 4-bit unsigned ints (0..15) with even last dim into uint8."""
    v = np.ascontiguousarray(vals, dtype=np.uint8)
    return (v[..., 0::2] | (v[..., 1::2] << 4)).astype(np.uint8)


def train_opq(
    sample_vectors,
    num_subspaces=16,
    K=PQ_CODEBOOK_SIZE,
    opq_iters=OPQ_ITERS,
    init_rotation=None,
    seed=42,
    kmeans_iters=OPQ_KMEANS_ITERS,
):
    """Learn an orthogonal rotation aligning vectors with the PQ subspaces."""
    D = sample_vectors.shape[1]
    d_sub = D // num_subspaces
    X = np.ascontiguousarray(sample_vectors, dtype=np.float32)

    if init_rotation is None:
        R = np.eye(D, dtype=np.float32)
    else:
        R = np.asarray(init_rotation, dtype=np.float32)

    X_proj = X @ R
    codebooks = np.zeros((num_subspaces, K, d_sub), dtype=np.float32)

    for _ in range(opq_iters):
        X_quantized = np.empty_like(X_proj)
        for m in range(num_subspaces):
            sl = slice(m * d_sub, (m + 1) * d_sub)
            centroids, labels = kmeans2(
                X_proj[:, sl],
                K,
                minit="points",
                iter=kmeans_iters,
                seed=seed + m,
            )
            codebooks[m] = centroids
            X_quantized[:, sl] = centroids[labels]

        U, _, Vt = np.linalg.svd(X.T @ X_quantized, full_matrices=False)
        R = (U @ Vt).astype(np.float32)
        X_proj = X @ R

    return R, codebooks


def build_index(db) -> None:
    """Build the 2-level IVF-PQ index (512 x 128 = 65,536 lists, 8B + 8B PQ16x4)."""
    log = step_logger("build")

    out_dir = os.path.dirname(db.super_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    num_records = db._get_num_records()
    rng = np.random.default_rng(42)

    if num_records >= 10_000_000:
        K1, K2 = 512, 128
        sample_size = 3_000_000
    else:
        K1, K2 = max(2, num_records // 1000), max(2, num_records // 1000)
        sample_size = min(num_records, 100_000)

    K_total = K1 * K2

    log(
        f"Step 0: Build started -> K1={K1}, K2={K2}, "
        f"sample={sample_size:,}, records={num_records:,}"
    )

    # --- Step 1: Uniform Random Sampling ---
    sample_idx = np.sort(rng.choice(num_records, size=sample_size, replace=False))
    db_mmap = np.memmap(
        db.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION)
    )

    sample = np.empty((sample_size, DIMENSION), dtype=np.float32)
    chunk_s = 50_000
    for i in range(0, sample_size, chunk_s):
        sl = sample_idx[i : i + chunk_s]
        sample[i : i + len(sl)] = db_mmap[sl]

    sample /= np.linalg.norm(sample, axis=1, keepdims=True) + 1e-12
    log(f"Step 1/8: sampled {sample_size:,} rows and normalized them")

    # --- Step 2: Variance-Balanced PCA + OPQ Rotation ---
    cov = np.cov(sample, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    idx_desc = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx_desc]
    eigenvalues = eigenvalues[idx_desc]

    sub_variances = np.zeros(M_SUBSPACES)
    sub_axes = [[] for _ in range(M_SUBSPACES)]
    for i in range(DIMENSION):
        target_sub = int(np.argmin(sub_variances))
        sub_axes[target_sub].append(i)
        sub_variances[target_sub] += eigenvalues[i]

    perm = np.concatenate(sub_axes)
    rot_matrix = eigenvectors[:, perm].astype(np.float32)

    opq_rows = min(sample_size, OPQ_SAMPLE_ROWS)
    rot_matrix, _ = train_opq(
        sample[:opq_rows],
        num_subspaces=M_SUBSPACES,
        K=PQ_CODEBOOK_SIZE,
        opq_iters=OPQ_ITERS,
        init_rotation=rot_matrix,
        seed=42,
        kmeans_iters=OPQ_KMEANS_ITERS,
    )
    for i in range(0, sample_size, chunk_s):
        end_i = min(i + chunk_s, sample_size)
        sample[i:end_i] = sample[i:end_i] @ rot_matrix
    log(
        f"Step 2/8: PCA-initialized OPQ rotation trained on {opq_rows:,} rows "
        f"({OPQ_ITERS} iterations)"
    )

    # --- Step 3 & 4: Two-Level Spherical Clustering ---
    super_c, super_labels = kmeans2(
        sample, K1, iter=20, minit="points", seed=42, spherical=True
    )
    super_c = super_c.astype(np.float32)
    for i in range(0, sample_size, chunk_s):
        end_i = min(i + chunk_s, sample_size)
        super_labels[i:end_i] = np.argmax(sample[i:end_i] @ super_c.T, axis=1)
    log(f"Step 3/8: level-1 spherical k-means trained {K1} super centroids")

    child_c = np.empty((K1, K2, DIMENSION), dtype=np.float32)
    for c in range(K1):
        mask = super_labels == c
        cell_vecs = sample[mask]
        if len(cell_vecs) >= K2:
            fc, _ = kmeans2(
                cell_vecs, K2, iter=15, minit="points", seed=42 + c, spherical=True
            )
        else:
            fc = sample[rng.choice(len(sample), size=K2, replace=True)].copy()
        fc /= np.linalg.norm(fc, axis=1, keepdims=True) + 1e-12
        child_c[c] = fc

    # Re-align each super centroid to the normalized mean of its K2 children
    super_c = np.mean(child_c, axis=1)
    super_c /= np.linalg.norm(super_c, axis=1, keepdims=True) + 1e-12
    log(f"Step 4/8: level-2 spherical k-means trained {K_total:,} child centroids")

    del sample, super_labels
    gc.collect()

    # --- Step 5: Multi-Parent Assignment (top 6 supers) ---
    tmp_assign_path = db.db_path + ".tmp_assign"
    tmp_codes_path = db.db_path + ".tmp_codes"
    tmp_codes_fine_path = db.db_path + ".tmp_codes_fine"

    assign_mmap = np.memmap(
        tmp_assign_path, dtype=np.int32, mode="w+", shape=(num_records,)
    )
    codes_mmap = np.memmap(
        tmp_codes_path, dtype=np.uint8, mode="w+", shape=(num_records, PQ_CODE_BYTES)
    )
    codes_fine_mmap = np.memmap(
        tmp_codes_fine_path,
        dtype=np.uint8,
        mode="w+",
        shape=(num_records, PQ_CODE_BYTES),
    )
    list_counts = np.zeros(K_total, dtype=np.int64)

    top_supers = min(6, K1)
    res_sample_size = min(num_records, 500_000)
    res_sample = np.empty((res_sample_size, DIMENSION), dtype=np.float32)
    res_collected = 0
    num_batches = (num_records + BUILD_BATCH_SIZE - 1) // BUILD_BATCH_SIZE
    res_per_batch = (res_sample_size + num_batches - 1) // num_batches

    child_c_flat = child_c.reshape(K_total, DIMENSION)

    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        b_len = end - start
        vecs = np.array(db_mmap[start:end], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs @ rot_matrix

        s_scores = vecs @ super_c.T
        best_s = np.argpartition(-s_scores, top_supers - 1, axis=1)[:, :top_supers]

        best_scores_batch = np.full(b_len, -np.inf, dtype=np.float32)
        f_ids = np.zeros(b_len, dtype=np.int32)
        for t_idx in range(top_supers):
            s_col = best_s[:, t_idx]
            order_s = np.argsort(s_col)
            sorted_s = s_col[order_s]
            uniq_s, split_idx, cnts = np.unique(
                sorted_s, return_index=True, return_counts=True
            )
            for u_s, s_i, cnt in zip(uniq_s, split_idx, cnts):
                row_idx = order_s[s_i : s_i + cnt]
                scores = vecs[row_idx] @ child_c[u_s].T
                local_best = np.argmax(scores, axis=1)
                local_max = scores[np.arange(cnt), local_best]
                better = local_max > best_scores_batch[row_idx]
                upd_rows = row_idx[better]
                best_scores_batch[upd_rows] = local_max[better]
                f_ids[upd_rows] = (int(u_s) * K2 + local_best[better]).astype(np.int32)

        assign_mmap[start:end] = f_ids
        list_counts += np.bincount(f_ids, minlength=K_total)

        need = res_sample_size - res_collected
        if need > 0:
            take = min(need, res_per_batch, b_len)
            step = max(1, b_len // take)
            pick = np.arange(0, step * take, step)[:take]
            res_sample[res_collected : res_collected + take] = (
                vecs[pick] - child_c_flat[f_ids[pick]]
            )
            res_collected += take

    log(
        f"Step 5/8: assigned all {num_records:,} rows to children; "
        f"collected {res_collected:,} residuals"
    )

    # --- Step 6: Residual-OPQ + int4 Child Quantization + Additive PQ16x4 ---
    opq_res_rows = min(res_collected, OPQ_SAMPLE_ROWS)
    res_rot, _ = train_opq(
        res_sample[:opq_res_rows],
        num_subspaces=M_SUBSPACES,
        K=PQ_CODEBOOK_SIZE,
        opq_iters=OPQ_ITERS,
        init_rotation=np.eye(DIMENSION, dtype=np.float32),
        seed=142,
        kmeans_iters=OPQ_KMEANS_ITERS,
    )
    rot_f16 = (rot_matrix @ res_rot).astype(np.float16)
    rot_matrix = rot_f16.astype(np.float32)

    super_c = super_c @ res_rot
    child_c = (child_c_flat @ res_rot).reshape(K1, K2, DIMENSION)

    super_max = float(np.max(np.abs(super_c))) + 1e-12
    super_i8_scale = np.float32(127.0 / super_max)
    super_i8 = np.round(super_c * super_i8_scale).astype(np.int8)
    super_i8.tofile(db.super_path)
    super_deq = super_i8.astype(np.float32) / super_i8_scale

    child_res_f32 = child_c - super_deq[:, None, :]
    child_res_max = float(np.percentile(np.abs(child_res_f32), 99.7)) + 1e-12
    child_i4_scale = np.float32(7.0 / child_res_max)
    child_res_q = np.clip(np.round(child_res_f32 * child_i4_scale), -7, 7).astype(
        np.int8
    )
    pack_4bit_nibbles((child_res_q + 7).reshape(K_total, DIMENSION)).tofile(
        db.child_path
    )

    child_f32 = (
        super_deq[:, None, :] + child_res_q.astype(np.float32) / child_i4_scale
    ).reshape(K_total, DIMENSION)

    res_sample = res_sample[:res_collected] @ res_rot
    res_sample_sub = res_sample.reshape(res_collected, M_SUBSPACES, SUB_DIM)

    cb_coarse = np.empty((M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM), dtype=np.float32)
    for m in range(M_SUBSPACES):
        cb, _ = kmeans2(
            res_sample_sub[:, m, :],
            PQ_CODEBOOK_SIZE,
            iter=20,
            minit="points",
            seed=100 + m,
        )
        cb_coarse[m] = cb.astype(np.float32)

    cb1_max = float(np.max(np.abs(cb_coarse))) + 1e-12
    cb1_scale = np.float32(127.0 / cb1_max)
    cb1_i8 = np.round(cb_coarse * cb1_scale).astype(np.int8)
    cb_coarse = cb1_i8.astype(np.float32) / cb1_scale

    cb1_norms_sq = np.sum(cb_coarse**2, axis=2)
    res_stage2 = np.empty_like(res_sample_sub)
    for m in range(M_SUBSPACES):
        dots = res_sample_sub[:, m, :] @ cb_coarse[m].T
        lbl = np.argmin(cb1_norms_sq[m][None, :] - 2.0 * dots, axis=1)
        res_stage2[:, m, :] = res_sample_sub[:, m, :] - cb_coarse[m][lbl]

    cb_fine = np.empty((M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM), dtype=np.float32)
    for m in range(M_SUBSPACES):
        cb, _ = kmeans2(
            res_stage2[:, m, :],
            PQ_CODEBOOK_SIZE,
            iter=20,
            minit="points",
            seed=200 + m,
        )
        cb_fine[m] = cb.astype(np.float32)

    cb2_max = float(np.max(np.abs(cb_fine))) + 1e-12
    cb2_scale = np.float32(127.0 / cb2_max)
    cb2_i8 = np.round(cb_fine * cb2_scale).astype(np.int8)
    cb_fine = cb2_i8.astype(np.float32) / cb2_scale

    with open(db.rot_cb_path, "wb") as f:
        f.write(rot_f16.tobytes())
        f.write(super_i8_scale.tobytes())
        f.write(child_i4_scale.tobytes())
        f.write(cb1_scale.tobytes())
        f.write(cb2_scale.tobytes())
        f.write(cb1_i8.tobytes())
        f.write(cb2_i8.tobytes())

    log(
        f"Step 6/8: additive 2-stage PQ16x4 codebooks trained; "
        f"wrote {db.rot_cb_path} and {db.child_path}"
    )

    del res_sample, res_sample_sub, res_stage2
    gc.collect()

    # --- Step 7: Additive 2-Stage PQ Encoding (8 B coarse + 8 B fine) ---
    cb1_norms_sq = np.sum(cb_coarse**2, axis=2)
    cb2_norms_sq = np.sum(cb_fine**2, axis=2)

    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        b_len = end - start
        vecs = np.array(db_mmap[start:end], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs @ rot_matrix

        f_ids = assign_mmap[start:end]
        vecs -= child_f32[f_ids]

        res_sub = vecs.reshape(b_len, M_SUBSPACES, SUB_DIM)
        raw_c1 = np.empty((b_len, M_SUBSPACES), dtype=np.uint8)
        raw_c2 = np.empty((b_len, M_SUBSPACES), dtype=np.uint8)
        for m in range(M_SUBSPACES):
            sub_m = res_sub[:, m, :]
            dots1 = sub_m @ cb_coarse[m].T
            dots1 *= -2.0
            dots1 += cb1_norms_sq[m][None, :]
            c1_m = np.argmin(dots1, axis=1).astype(np.uint8)
            raw_c1[:, m] = c1_m

            sub_m -= cb_coarse[m][c1_m]
            dots2 = sub_m @ cb_fine[m].T
            dots2 *= -2.0
            dots2 += cb2_norms_sq[m][None, :]
            raw_c2[:, m] = np.argmin(dots2, axis=1).astype(np.uint8)

        codes_mmap[start:end] = pack_4bit_nibbles(raw_c1)
        codes_fine_mmap[start:end] = pack_4bit_nibbles(raw_c2)
        if (start // BUILD_BATCH_SIZE) % 10 == 0:
            codes_mmap.flush()
            codes_fine_mmap.flush()

    assign_mmap.flush()
    codes_mmap.flush()
    codes_fine_mmap.flush()
    log(f"Step 7/8: encoded all {num_records:,} rows into 8B coarse + 8B fine codes")

    # --- Step 8: Counting Sort Disk Write ---
    offsets = np.zeros(K_total + 1, dtype=np.int64)
    np.cumsum(list_counts, out=offsets[1:])

    child_meta = np.zeros(K_total, dtype=CHILD_META_DTYPE)
    child_meta["offset"] = offsets[:-1].astype(np.uint32)
    child_meta["length"] = list_counts.astype(np.uint32)
    child_meta.tofile(db.child_meta_path)

    codes_out = np.memmap(
        db.codes_path, dtype=np.uint8, mode="w+", shape=(num_records, PQ_CODE_BYTES)
    )
    codes_fine_out = np.memmap(
        db.codes_fine_path,
        dtype=np.uint8,
        mode="w+",
        shape=(num_records, PQ_CODE_BYTES),
    )
    ids_out = np.memmap(db.ids_path, dtype=np.uint32, mode="w+", shape=(num_records,))

    cursors = offsets[:-1].copy()

    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)
        f_ids = np.array(assign_mmap[start:end])
        b_codes = np.array(codes_mmap[start:end])
        b_codes_fine = np.array(codes_fine_mmap[start:end])
        row_ids = np.arange(start, end, dtype=np.uint32)

        order = np.argsort(f_ids, kind="mergesort")
        sorted_f = f_ids[order]

        unique_f, split_idx, counts = np.unique(
            sorted_f, return_index=True, return_counts=True
        )
        for u_f, s_i, cnt in zip(unique_f, split_idx, counts):
            pos = cursors[u_f]
            sl = order[s_i : s_i + cnt]
            codes_out[pos : pos + cnt] = b_codes[sl]
            codes_fine_out[pos : pos + cnt] = b_codes_fine[sl]
            ids_out[pos : pos + cnt] = row_ids[sl]
            cursors[u_f] += cnt

    codes_out.flush()
    codes_fine_out.flush()
    ids_out.flush()

    del (
        codes_out,
        codes_fine_out,
        ids_out,
        assign_mmap,
        codes_mmap,
        codes_fine_mmap,
        db_mmap,
    )
    os.remove(tmp_assign_path)
    os.remove(tmp_codes_path)
    os.remove(tmp_codes_fine_path)

    log(
        f"Step 8/8: counting-sort write done -> {db.codes_path}, "
        f"{db.codes_fine_path}, {db.ids_path}; index build complete"
    )
