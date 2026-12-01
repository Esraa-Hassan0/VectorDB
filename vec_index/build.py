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
    """Pure-NumPy Lloyd's k-means (drop-in replacement for scipy.cluster.vq.kmeans2).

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
    chunk_size = int(max(1_000, min(50_000, 50_000_000 // max(1, k))))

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
                # ||x||^2 is constant across centroids for a given x
                scores = c_norms_sq[None, :] - 2.0 * (xb @ centroids.T)
                lbl = np.argmin(scores, axis=1).astype(np.int32)
            labels[start:end] = lbl

            np.add.at(new_sums, lbl, xb)
            counts += np.bincount(lbl, minlength=k)

        non_empty = counts > 0
        centroids[non_empty] = (
            new_sums[non_empty] / counts[non_empty, None]
        ).astype(np.float32)
        if spherical:
            centroids[non_empty] /= (
                np.linalg.norm(centroids[non_empty], axis=1, keepdims=True) + 1e-12
            )

    return centroids, labels


def pack_4bit_nibbles(vals: np.ndarray) -> np.ndarray:
    """Pack an array of 4-bit unsigned ints (0..15) with even last dim into uint8.

    Low nibble holds even index, high nibble holds odd index:
      byte[i] = vals[..., 2*i] | (vals[..., 2*i + 1] << 4)
    """
    v = np.ascontiguousarray(vals, dtype=np.uint8)
    return (v[..., 0::2] | (v[..., 1::2] << 4)).astype(np.uint8)


def train_opq(
    sample_vectors,
    num_subspaces=16,
    K=256,  # The number of clusters (centroids) allowed per subspace.
    opq_iters=10,
    init_rotation=None,
    seed=42,
    kmeans_iters=15,
):
    """Learn an orthogonal rotation that aligns the space with PQ subspaces.

    OPQ alternates between two steps:

      1. Quantize the rotated data with one K-entry codebook per subspace.
      2. Solve the orthogonal Procrustes problem for the rotation that best
         maps the original data onto its own quantized reconstruction.

    The resulting rotation spreads quantization error evenly across subspaces,
    which is what the residual PQ stage later benefits from. ``init_rotation``
    lets the refinement start from a sensible basis (e.g. a variance-balanced
    PCA rotation) instead of the identity.

    Returns the rotation ``R`` (D x D) and the last iteration's codebooks
    (``num_subspaces`` x K x D/``num_subspaces``).
    """
    D = sample_vectors.shape[1]  # number of dimensions
    d_sub = D // num_subspaces  # number of dimensions per subspace

    # serves as a critical hardware optimization boundary. It guarantees that the raw memory
    # block is perfectly aligned for CPU cache architectures and SIMD vector instructions before
    # the mathematically intense OPQ loop begins.
    X = np.ascontiguousarray(
        sample_vectors, dtype=np.float32
    )  # make sure the sample vectors are in contiguous memory and of type float32

    if init_rotation is None:
        R = np.eye(D, dtype=np.float32)
    else:
        R = np.asarray(init_rotation, dtype=np.float32)

    X_proj = X @ R
    codebooks = np.zeros((num_subspaces, K, d_sub), dtype=np.float32)

    for _ in range(opq_iters):
        X_quantized = np.empty_like(X_proj)

        for m in range(num_subspaces):
            sl = slice(
                m * d_sub, (m + 1) * d_sub
            )  # slice the subspace dimensions for the m-th subspace
            centroids, labels = kmeans2(
                X_proj[:, sl],
                K,
                minit="points",
                iter=kmeans_iters,
                seed=seed + m,
            )
            codebooks[m] = centroids  # store the centroids for the m-th subspace
            X_quantized[:, sl] = centroids[
                labels
            ]  # reconstruct the quantized vectors for the m-th subspace

        # Orthogonal Procrustes: closest rotation mapping X onto its
        # quantized reconstruction (right-multiply convention: X @ R).
        U, _, Vt = np.linalg.svd(X.T @ X_quantized, full_matrices=False)

        # Building the Perfect Rotation: A mathematical theorem proves that if you take
        # the U and V.T matrices from the SVD of X.T @ X_quantized and multiply them together
        # (U V.T), the result is the absolute closest orthogonal matrix to the original correlation matrix.
        R = (U @ Vt).astype(np.float32)
        X_proj = X @ R

    return R, codebooks


def build_index(db) -> None:
    """
    1. Sample rows from the DB file.
    2. PCA rotation: rebalance variance across the 16 subspaces.
    3. Level-1 k-means -> K1 "super" centroids.
    4. Level-2 k-means -> K2 "child" centroids per super cluster,
       then quantize both levels to int8 (space saving).
    5. Assign every row to its best child (searching the top 3 supers).
    6. Train a residual PQ codebook on (vector - assigned centroid).
    7. Encode every row's residual into 16 PQ code bytes.
    8. Counting-sort codes+IDs by child cluster onto disk so a query
       can scan a cluster's block sequentially.
    """
    log = step_logger("build")

    # Ensure the output index directory (e.g. generated_index/) exists upfront.
    out_dir = os.path.dirname(db.super_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    num_records = db._get_num_records()
    rng = np.random.default_rng(42)  # fixed seed -> reproducible builds

    # Scale down cluster counts if running on the tiny 10k test DB
    if num_records >= 10_000_000:
        # Full-size DB: 512 supers * 128 children = 65,536 lists (~305 rows/list).
        # Doubling K_total halves average list size so every probe scans ~2x
        # fewer PQ codes for the same recall, while K1=512 keeps the super scan
        # tiny (32 KB int8).
        K1, K2 = 512, 128
        sample_size = 3_000_000
    else:
        # Small DB: keep clusters proportional (~1 per 1000 rows) so
        # the sample isn't split into more cells than it has points.
        K1, K2 = max(2, num_records // 1000), max(2, num_records // 1000)
        sample_size = min(num_records, 100_000)

    K_total = K1 * K2  # flat index = super * K2 + child

    log(
        f"Step 0: Build started -> K1={K1}, K2={K2}, "
        f"sample={sample_size}, records={num_records}"
    )

    # --- Step 1: Random Sampling Across Whole File ---
    # Sorted indices -> reads walk the memmap roughly forward (fewer seeks).
    sample_idx = np.sort(rng.choice(num_records, size=sample_size, replace=False))

    # Map the whole DB into memory without copying it (OS pages it in on demand).
    db_mmap = np.memmap(
        db.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION)
    )

    # Pull the sample in chunks to avoid a giant fancy-index allocation.
    sample = np.empty((sample_size, DIMENSION), dtype=np.float32)
    chunk_s = 50_000
    for i in range(0, sample_size, chunk_s):
        sl = sample_idx[i : i + chunk_s]  # slice of sample indices for this chunk
        sample[i : i + len(sl)] = db_mmap[
            sl
        ]  # read the corresponding rows from the memmap into the sample array

    # Normalize sample
    sample /= np.linalg.norm(sample, axis=1, keepdims=True) + 1e-12
    log(f"Step 1/8: sampled {sample_size} rows and normalized them")

    # --- Step 2: PCA + OPQ Rotation (Variance Balancing + PQ Alignment) ---
    # PCA finds the directions of maximum spread. Rotating the data into
    # them means later quantization error is spread evenly instead of
    # being wasted on near-zero (low-variance) dimensions.
    cov = np.cov(sample, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)

    # Sort axes by descending variance
    idx_desc = np.argsort(eigenvalues)[::-1]
    eigenvectors = eigenvectors[:, idx_desc]
    eigenvalues = eigenvalues[idx_desc]

    # Greedily assign axes to the 16 subspaces to balance variance
    # (each of the 4-dim chunks ends up with roughly equal total variance,
    #  so a single PQ codebook resolution works well for every chunk).
    sub_variances = np.zeros(M_SUBSPACES)
    sub_axes = [[] for _ in range(M_SUBSPACES)]
    for i in range(DIMENSION):
        target_sub = np.argmin(sub_variances)  # least-loaded subspace
        sub_axes[target_sub].append(i)
        sub_variances[target_sub] += eigenvalues[i]

    # `perm` reorders the 64 PCA axes so consecutive groups of 4 land in
    # the same subspace; rot_matrix maps original -> rotated coordinates.
    perm = np.concatenate(sub_axes)
    rot_matrix = eigenvectors[:, perm].astype(np.float32)

    # Refine the PCA basis with OPQ: alternate between PQ-quantizing the
    # rotated sample and re-solving for the rotation that best reconstructs
    # it. The variance-balanced PCA matrix is only the starting point, so the
    # final rotation is both balanced and aligned with the PQ subspaces.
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
    # Rotate sample in-place in 50k-row chunks so we never hold two 768 MB
    # copies of `sample` in RAM simultaneously.
    for i in range(0, sample_size, chunk_s):
        end_i = min(i + chunk_s, sample_size)
        sample[i:end_i] = sample[i:end_i] @ rot_matrix
    log(
        f"Step 2/8: PCA-initialized OPQ rotation trained on {opq_rows} rows "
        f"({OPQ_ITERS} iterations)"
    )

    # --- Step 3 & 4: Two-Level Spherical Clustering & int8 Quantization ---
    # Level 1: partition the sample into K1 coarse "super" clusters using
    # spherical k-means (directly optimizes cosine similarity).
    super_c, super_labels = kmeans2(
        sample, K1, iter=20, minit="points", seed=42, spherical=True
    )
    super_c = super_c.astype(np.float32)

    # Reassign in chunks so we never allocate a (sample_size x K1) matrix
    # (3M x 512 x 4 B = 6.14 GB!).
    for i in range(0, sample_size, chunk_s):
        end_i = min(i + chunk_s, sample_size)
        super_labels[i:end_i] = np.argmax(sample[i:end_i] @ super_c.T, axis=1)
    log(f"Step 3/8: level-1 spherical k-means trained {K1} super centroids")

    # Level 2: inside each super cluster, split into K2 finer "child"
    # clusters using spherical k-means.
    child_c = np.empty((K1, K2, DIMENSION), dtype=np.float32)
    for c in range(K1):
        mask = super_labels == c
        cell_vecs = sample[mask]
        if len(cell_vecs) >= K2:
            fc, _ = kmeans2(
                cell_vecs, K2, iter=15, minit="points", seed=42 + c, spherical=True
            )
        else:
            # Not enough points to cluster properly -> fall back to
            # sampling actual rows as centroids (with replacement).
            fc = sample[rng.choice(len(sample), size=K2, replace=True)].copy()
        fc /= np.linalg.norm(fc, axis=1, keepdims=True) + 1e-12
        child_c[c] = fc

    # Re-align each super centroid with the normalized mean of its K2 child
    # centroids so coarse query-time routing directly reflects the child lists.
    super_c = np.mean(child_c, axis=1)
    super_c /= np.linalg.norm(super_c, axis=1, keepdims=True) + 1e-12

    # Global scale for int8 quantization
    # One shared scale keeps every centroid in the same [-127, 127]
    # grid, so a single multiplier dequantizes everything later.
    global_max = max(np.max(np.abs(super_c)), np.max(np.abs(child_c)))
    i8_scale = np.float32(127.0 / global_max)

    super_i8 = np.round(super_c * i8_scale).astype(np.int8)
    child_i8 = np.round(child_c * i8_scale).astype(np.int8)

    super_i8.tofile(db.super_path)
    log(
        f"Step 4/8: level-2 k-means trained {K_total} child centroids; "
        f"quantized to int8 and wrote {db.super_path}"
    )

    # Free the 3M-row clustering sample (~768 MB) before allocating the
    # 1M-row residual training sample so peak build RAM stays well under 1.5 GB.
    del sample, super_labels
    gc.collect()

    # --- Step 5: Multi-Parent Assignment ---
    # Scratch files: per-row child ID, coarse 8B PQ codes, and fine 8B PQ codes.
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
    list_counts = np.zeros(K_total, dtype=np.int64)  # rows per child cluster

    # Use 6 super-clusters for boundary-aware routing
    # (a row near a super boundary may belong to a child of a neighbour,
    #  so we score all 6*K2 candidate children, not just the nearest K2).
    top_supers = min(6, K1)

    # Collect a 500k subsample of residuals uniformly across all batches
    # (storing all 20M residuals would need as much RAM as the DB itself).
    res_sample_size = min(num_records, 500_000)
    res_sample = np.empty((res_sample_size, DIMENSION), dtype=np.float32)
    res_collected = 0
    num_batches = (num_records + BUILD_BATCH_SIZE - 1) // BUILD_BATCH_SIZE
    res_per_batch = (res_sample_size + num_batches - 1) // num_batches

    # Dequantized child centroids for residual collection.
    child_f32_all = child_i8.reshape(K_total, DIMENSION).astype(np.float32) / i8_scale

    for start in range(0, num_records, BUILD_BATCH_SIZE):
        end = min(start + BUILD_BATCH_SIZE, num_records)  # slice for this batch
        b_len = end - start
        vecs = np.array(db_mmap[start:end], dtype=np.float32)
        vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
        vecs = vecs @ rot_matrix  # same normalize + rotate as at query time

        # Find top_supers super-clusters
        s_scores = vecs @ super_c.T  # (batch, K1) similarity scores
        best_s = np.argpartition(-s_scores, top_supers - 1, axis=1)[:, :top_supers]

        # Group rows by super-cluster ID so each super uses a single BLAS
        # matmul (faster than per-row einsum and uses minimal transient RAM).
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
                scores = vecs[row_idx] @ child_c[u_s].T  # (cnt, K2) BLAS GEMM
                local_best = np.argmax(scores, axis=1)
                local_max = scores[np.arange(cnt), local_best]
                better = local_max > best_scores_batch[row_idx]
                upd_rows = row_idx[better]
                best_scores_batch[upd_rows] = local_max[better]
                f_ids[upd_rows] = (int(u_s) * K2 + local_best[better]).astype(np.int32)

        assign_mmap[start:end] = f_ids  # write the assigned child IDs for this batch
        list_counts += np.bincount(
            f_ids, minlength=K_total
        )  # update counts of rows per child cluster

        # Collect residuals uniformly across the dataset for PQ training
        need = res_sample_size - res_collected
        if need > 0:
            take = min(need, res_per_batch, b_len)
            step = max(1, b_len // take)
            pick = np.arange(0, step * take, step)[:take]
            assigned_centroids = child_f32_all[f_ids[pick]]
            res_sample[res_collected : res_collected + take] = (
                vecs[pick] - assigned_centroids
            )
            res_collected += take

    log(
        f"Step 5/8: assigned all {num_records} rows to children; "
        f"collected {res_collected} residuals"
    )

    # --- Step 6: Residual-OPQ Rotation Refinement & Codebook Training ---
    # Refine the orthogonal rotation R on the actual residuals (x - c) so the
    # 16 4-dim subspaces minimize residual quantization distortion, and fold
    # that residual rotation into rot_matrix + super/child centroids.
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
    rot_matrix = (rot_matrix @ res_rot).astype(np.float32)
    super_c = super_c @ res_rot
    child_c = child_c.reshape(K_total, DIMENSION) @ res_rot
    child_c = child_c.reshape(K1, K2, DIMENSION)

    # Quantize super centroids to int8 (64 B) and child residuals (child - super_deq)
    # to packed int4 (32 B, values in [-7, +7] stored as [0..14]).
    super_max = float(np.max(np.abs(super_c))) + 1e-12
    super_i8_scale = np.float32(127.0 / super_max)
    super_i8 = np.round(super_c * super_i8_scale).astype(np.int8)
    super_i8.tofile(db.super_path)
    super_deq = super_i8.astype(np.float32) / super_i8_scale

    child_res_f32 = child_c - super_deq[:, None, :]
    child_res_max = float(np.percentile(np.abs(child_res_f32), 99.7)) + 1e-12
    child_i4_scale = np.float32(7.0 / child_res_max)
    child_res_q = np.clip(
        np.round(child_res_f32 * child_i4_scale), -7, 7
    ).astype(np.int8)
    child_packed = pack_4bit_nibbles(
        (child_res_q + 7).reshape(K_total, DIMENSION)
    )  # (K_total, 32) uint8
    child_packed.tofile(db.child_path)

    # Exact reconstructed child centroids used at query time:
    # child_hat = super_deq + child_res_q / child_i4_scale
    child_f32 = (
        super_deq[:, None, :] + child_res_q.astype(np.float32) / child_i4_scale
    ).reshape(K_total, DIMENSION)

    res_sample = res_sample[:res_collected] @ res_rot

    # Stage A codebook: 16 subspaces x 16 codewords (4-bit -> 8 B/row)
    cb_coarse = np.empty((M_SUBSPACES, PQ_CODEBOOK_SIZE, SUB_DIM), dtype=np.float32)
    res_sample_sub = res_sample.reshape(res_collected, M_SUBSPACES, SUB_DIM)
    res_stage2 = np.empty_like(res_sample_sub)
    for m in range(M_SUBSPACES):
        cb, lbl = kmeans2(
            res_sample_sub[:, m, :],
            PQ_CODEBOOK_SIZE,
            iter=20,
            minit="points",
            seed=100 + m,
        )
        cb_coarse[m] = cb.astype(np.float32)
        res_stage2[:, m, :] = res_sample_sub[:, m, :] - cb_coarse[m][lbl]

    # Quantize Stage A codebook to int8 so Stage B trains on exact Stage A residuals
    cb1_max = float(np.max(np.abs(cb_coarse))) + 1e-12
    cb1_scale = np.float32(127.0 / cb1_max)
    cb1_i8 = np.round(cb_coarse * cb1_scale).astype(np.int8)
    cb_coarse = cb1_i8.astype(np.float32) / cb1_scale

    # Recompute exact residuals after int8 Stage A quantization
    cb1_norms_sq = np.sum(cb_coarse**2, axis=2)
    for m in range(M_SUBSPACES):
        dots = res_sample_sub[:, m, :] @ cb_coarse[m].T
        lbl = np.argmin(cb1_norms_sq[m][None, :] - 2.0 * dots, axis=1)
        res_stage2[:, m, :] = res_sample_sub[:, m, :] - cb_coarse[m][lbl]

    # Stage B codebook: 16 subspaces x 16 codewords on Stage A residual (8 B/row)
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

    # Quantize rotation matrix to float16
    rot_f16 = rot_matrix.astype(np.float16)
    rot_matrix = rot_f16.astype(np.float32)

    # Write the bundled float16 rotation + 4 scales + 2 int8 codebooks (10,256 B)
    with open(db.rot_cb_path, "wb") as f:
        f.write(rot_f16.tobytes())
        f.write(super_i8_scale.tobytes())
        f.write(child_i4_scale.tobytes())
        f.write(cb1_scale.tobytes())
        f.write(cb2_scale.tobytes())
        f.write(cb1_i8.tobytes())
        f.write(cb2_i8.tobytes())

    log(
        f"Step 6/8: additive 2-stage PQ16x4 codebooks trained "
        f"(2x{M_SUBSPACES}x{PQ_CODEBOOK_SIZE}); wrote {db.rot_cb_path} and {db.child_path}"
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
        vecs -= child_f32[f_ids]  # residual = x_rot - child_hat (in-place)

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

            # Stage B encodes residual of Stage A in-place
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

    log(
        f"Step 7/8: encoded all {num_records} rows into "
        f"{PQ_CODE_BYTES}B coarse + {PQ_CODE_BYTES}B fine PQ16x4 codes"
    )

    # --- Step 8: Counting Sort Disk Write ---
    offsets = np.zeros(K_total + 1, dtype=np.int64)
    np.cumsum(list_counts, out=offsets[1:])

    # Separate child metadata file: 4 B uint32 offset + 4 B uint32 length (8 B/child)
    child_meta = np.zeros(K_total, dtype=CHILD_META_DTYPE)
    child_meta["offset"] = offsets[:-1].astype(np.uint32)
    child_meta["length"] = list_counts.astype(np.uint32)
    child_meta.tofile(db.child_meta_path)

    # Final on-disk layout, all three sorted by cluster membership.
    codes_out = np.memmap(
        db.codes_path,
        dtype=np.uint8,
        mode="w+",
        shape=(num_records, PQ_CODE_BYTES),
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

    del codes_out, codes_fine_out, ids_out, assign_mmap, codes_mmap, codes_fine_mmap, db_mmap
    os.remove(tmp_assign_path)
    os.remove(tmp_codes_path)
    os.remove(tmp_codes_fine_path)

    log(
        f"Step 8/8: counting-sort write done -> {db.codes_path}, "
        f"{db.codes_fine_path}, {db.ids_path}; index build complete"
    )
