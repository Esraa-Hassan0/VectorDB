"""
vec_db.py -- a disk-based approximate nearest neighbour (ANN) index.

Design in one paragraph: vectors live in a flat fixed-width file
(`saved_db.dat`). Offline, we build a two-level (super -> child) k-means
index over a PCA-rotated copy of the data, quantize the centroids to int8,
encode every vector's residual with 16-byte residual PQ, and physically
sort rows by cluster so a query reads contiguous blocks. At query time the
same normalize -> rotate -> coarse scan -> PQ scan -> shortlist -> exact
re-rank pipeline runs with zero caching, and every disk read is counted
against `bytes_read` for grading.

Run `python vec_db.py` to self-audit that `bytes_read` matches real OS reads.
"""

import os
import time

import numpy as np
from scipy.cluster.vq import kmeans2

from adb_project_generate_dataset import _detect_device, _load_model

# --- Global layout constants -------------------------------------------
# The raw DB file is a flat array of fixed-width records, one per vector.
DIMENSION = 64  # each embedding has 64 float32 components
ROW_BYTES = 256  # 64 floats * 4 bytes = bytes per record (row) on disk
M_SUBSPACES = 16  # residual PQ cuts the vector into 16 chunks...
SUB_DIM = (
    4  # ...of 64 / 16 = 4 dims each; every chunk gets its own 256-centroid codebook
)

# The grading cost weights
C_COST = 100
FLOAT32_VECTOR_BYTES = 256


def _pread(fd: int, size: int, offset: int) -> bytes:
    """Portable positional read for Windows/Linux."""
    if hasattr(os, "pread"):
        return os.pread(fd, size, offset)
    os.lseek(fd, offset, os.SEEK_SET)
    return os.read(fd, size)


class VecDB:
    def __init__(
        self, database_file_path="saved_db.dat", index_file_path=None, new_db=True
    ) -> None:
        self.db_path = database_file_path
        # If no separate index path is given, all index sidecar files are
        # derived from the DB path itself (e.g. saved_db.dat.super.i8).
        base = index_file_path if index_file_path is not None else database_file_path

        # Sidecar files produced by _build_index():
        #   .rot_codebook.f32 -> rotation matrix (64x64) + int8 scale + PQ codebook
        #   .super.i8         -> level-1 (super) centroids, quantized to int8
        #   .child.i8         -> level-2 (child) centroids + list offsets/lengths
        #   .codes.u8         -> 16-byte PQ code per row, sorted by child cluster
        #   .ids.u32          -> original row IDs, stored alongside the codes
        self.rot_cb_path = base + ".rot_codebook.f32"
        self.super_path = base + ".super.i8"
        self.child_path = base + ".child.i8"
        self.codes_path = base + ".codes.u8"
        self.ids_path = base + ".ids.u32"

        if new_db:
            self._build_index()

    def _get_num_records(self) -> int:
        # Records are fixed width, so the row count is just file size / row size.
        return os.path.getsize(self.db_path) // ROW_BYTES

    def insert_records(self, rows: list[np.ndarray]) -> None:
        """Appends new vectors to the raw database file."""
        if not rows:
            return

        data = np.asarray(rows, dtype=np.float32)
        with open(self.db_path, "ab") as f:
            f.write(data.tobytes())

        # If the grader inserts records dynamically during testing,
        # the static index must be rebuilt to reflect the new rows.
        self._build_index()

    def read_rows(self, row_ids: list[int]) -> np.ndarray:
        """Reads specific rows from the raw database file by their IDs."""
        result = np.empty((len(row_ids), DIMENSION), dtype=np.float32)

        fd = os.open(self.db_path, os.O_RDONLY)
        try:
            for i, r_id in enumerate(row_ids):
                buf = _pread(fd, ROW_BYTES, int(r_id) * ROW_BYTES)
                result[i] = np.frombuffer(buf, dtype=np.float32)
        finally:
            os.close(fd)

        return result

    # ------------------------------------------------------------------
    # 1. OFFLINE INDEX BUILDING (Experiment 2 Pipeline)
    # ------------------------------------------------------------------
    def _build_index(self):
        """
        Builds the whole index from scratch in 8 steps:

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
        _t0 = time.time()

        def _step(msg):
            print(f"[build] {msg} ({time.time() - _t0:.2f}s)", flush=True)

        num_records = self._get_num_records()
        rng = np.random.default_rng(42)  # fixed seed -> reproducible builds

        # Scale down cluster counts if running on the tiny 10k test DB
        if num_records >= 10_000_000:
            # Full-size DB: 256 supers * 128 children = 32,768 lists,
            # and a 3M-row sample keeps k-means tractable.
            K1, K2 = 256, 128
            sample_size = 3_000_000
        else:
            # Small DB: keep clusters proportional (~1 per 1000 rows) so
            # the sample isn't split into more cells than it has points.
            K1, K2 = max(2, num_records // 1000), max(2, num_records // 1000)
            sample_size = min(num_records, 100_000)

        K_total = (
            K1 * K2
        )  # total number of child clusters (flat index = super*K2 + child)

        _step(
            f"Step 0: Build started -> K1={K1}, K2={K2}, "
            f"sample={sample_size}, records={num_records}"
        )

        # --- Step 1: Random Sampling Across Whole File ---
        # Sorted indices -> reads walk the memmap roughly forward (fewer seeks).
        sample_idx = np.sort(rng.choice(num_records, size=sample_size, replace=False))
        # Map the whole DB into memory without copying it (OS pages it in on demand).
        db_mmap = np.memmap(
            self.db_path, dtype=np.float32, mode="r", shape=(num_records, DIMENSION)
        )

        # Pull the sample in chunks to avoid a giant fancy-index allocation.
        sample = np.empty((sample_size, DIMENSION), dtype=np.float32)
        chunk_s = 50_000
        for i in range(0, sample_size, chunk_s):
            sl = sample_idx[i : i + chunk_s]
            sample[i : i + len(sl)] = db_mmap[sl]

        # Normalize sample
        sample /= np.linalg.norm(sample, axis=1, keepdims=True) + 1e-12
        _step(f"Step 1/8: sampled {sample_size} rows and normalized them")

        # --- Step 2: PCA Rotation (Variance Balancing) ---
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
        sample = sample @ rot_matrix
        _step("Step 2/8: PCA rotation computed and applied to the sample")

        # --- Step 3 & 4: Two-Level Clustering & int8 Quantization ---
        # Level 1: partition the sample into K1 coarse "super" clusters.
        super_c, super_labels = kmeans2(sample, K1, iter=20, minit="points", seed=42)
        super_c = super_c.astype(np.float32)
        # Normalize centroids so cosine similarity == plain dot product.
        super_c /= np.linalg.norm(super_c, axis=1, keepdims=True) + 1e-12

        # Reassign exactly using dot product
        # (kmeans2's final labels can drift from the normalized centroids).
        super_labels = np.argmax(sample @ super_c.T, axis=1)
        _step(f"Step 3/8: level-1 k-means trained {K1} super centroids")

        # Level 2: inside each super cluster, split into K2 finer "child"
        # clusters. These are the lists rows are physically grouped into.
        child_c = np.empty((K1, K2, DIMENSION), dtype=np.float32)
        for c in range(K1):
            mask = super_labels == c
            cell_vecs = sample[mask]
            if len(cell_vecs) >= K2:
                fc, _ = kmeans2(cell_vecs, K2, iter=15, minit="points", seed=42 + c)
            else:
                # Not enough points to cluster properly -> fall back to
                # sampling actual rows as centroids (with replacement).
                fc = sample[rng.choice(len(sample), size=K2, replace=True)].copy()
            fc /= np.linalg.norm(fc, axis=1, keepdims=True) + 1e-12
            child_c[c] = fc

        # Global scale for int8 quantization
        # One shared scale keeps every centroid in the same [-127, 127]
        # grid, so a single multiplier dequantizes everything later.
        global_max = max(np.max(np.abs(super_c)), np.max(np.abs(child_c)))
        i8_scale = np.float32(127.0 / global_max)

        super_i8 = np.round(super_c * i8_scale).astype(np.int8)
        child_i8 = np.round(child_c * i8_scale).astype(np.int8)

        super_i8.tofile(self.super_path)
        _step(
            f"Step 4/8: level-2 k-means trained {K_total} child centroids; "
            f"quantized to int8 and wrote {self.super_path}"
        )

        # --- Step 5: Multi-Parent Assignment ---
        # Scratch files: per-row child ID and PQ codes, written as memmaps
        # because both are num_records-sized and don't fit comfortably in RAM.
        tmp_assign_path = self.db_path + ".tmp_assign"
        tmp_codes_path = self.db_path + ".tmp_codes"

        assign_mmap = np.memmap(
            tmp_assign_path, dtype=np.int32, mode="w+", shape=(num_records,)
        )

        codes_mmap = np.memmap(
            tmp_codes_path, dtype=np.uint8, mode="w+", shape=(num_records, M_SUBSPACES)
        )

        list_counts = np.zeros(K_total, dtype=np.int64)  # rows per child cluster

        batch_size = 200_000  # rows processed per pass; bounds peak memory
        # Use 3 super-clusters for boundary-aware routing
        # (a row near a super boundary may belong to a child of a neighbour,
        #  so we score all 3*K2 candidate children, not just the nearest K2).
        top_supers = min(3, K1)

        # We will collect a 1M subsample of residuals to train the codebook
        # (storing all 20M residuals would need as much RAM as the DB itself).
        res_sample_size = min(num_records, 1_000_000)
        res_sample = np.empty((res_sample_size, DIMENSION), dtype=np.float32)
        res_collected = 0

        # Flatten (K1, K2, dim) -> (K_total, dim) so a child's flat index is
        # simply super * K2 + local_child.
        child_c_flat = child_c.reshape(K_total, DIMENSION)

        for start in range(0, num_records, batch_size):
            end = min(start + batch_size, num_records)
            vecs = np.array(db_mmap[start:end], dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            vecs = vecs @ rot_matrix  # same normalize + rotate as at query time

            # Find top 3 super-clusters
            s_scores = vecs @ super_c.T  # (batch, K1) similarity scores
            best_s = np.argpartition(-s_scores, top_supers - 1, axis=1)[:, :top_supers]

            # Evaluate all children of those 3 supers
            f_ids = np.empty(end - start, dtype=np.int32)
            for i in range(end - start):
                c_idx = best_s[i]
                # Expand the 3 chosen supers into their flat child indices:
                # [s*K2, s*K2+1, ..., s*K2+K2-1] for each super.
                c_child_idx = (c_idx[:, None] * K2 + np.arange(K2)).flatten()
                c_child_centers = child_c_flat[c_child_idx]
                best_local = np.argmax(vecs[i] @ c_child_centers.T)
                f_ids[i] = c_child_idx[best_local]

            assign_mmap[start:end] = f_ids
            list_counts += np.bincount(f_ids, minlength=K_total)

            # Collect residuals for PQ training
            need = res_sample_size - res_collected
            if need > 0:
                take = min(need, len(vecs))
                # Dequantized centroid: child_i8 / i8_scale
                assigned_centroids = (
                    child_i8.reshape(K_total, DIMENSION)[f_ids[:take]].astype(
                        np.float32
                    )
                    / i8_scale
                )
                # residual = rotated vector - its (dequantized) child centroid
                res_sample[res_collected : res_collected + take] = (
                    vecs[:take] - assigned_centroids
                )
                res_collected += take

        _step(
            f"Step 5/8: assigned all {num_records} rows to children; "
            f"collected {res_collected} residuals"
        )

        # --- Step 6: Residual PQ Training ---
        # Each of the 16 subspaces gets its own 256-centroid codebook (k-means
        # over the 4-dim residual chunks), stored as (m, centroid, dim).
        codebook = np.empty((M_SUBSPACES, 256, SUB_DIM), dtype=np.float32)
        res_sample_sub = res_sample.reshape(res_sample_size, M_SUBSPACES, SUB_DIM)
        for m in range(M_SUBSPACES):
            cb, _ = kmeans2(
                res_sample_sub[:, m, :], 256, iter=20, minit="points", seed=100 + m
            )
            codebook[m] = cb.astype(np.float32)

        # Write the bundled rotation, scale, and codebook
        # (one file, fixed layout: 16384B matrix + 4B scale + 65536B codebook,
        #  so a query can read it in a single sequential read).
        with open(self.rot_cb_path, "wb") as f:
            f.write(rot_matrix.tobytes())
            f.write(i8_scale.tobytes())
            f.write(codebook.tobytes())

        _step(
            f"Step 6/8: residual PQ codebook trained ({M_SUBSPACES}x256); "
            f"wrote {self.rot_cb_path}"
        )

        del res_sample, res_sample_sub  # free the residual sample before encoding

        # --- Step 7: PQ Encoding ---
        # Precompute squared codebook norms so the nearest-centroid search
        # becomes ||cb||^2 - 2*(q.cb): one matmul instead of a full distance matrix.
        cb_norms_sq = np.sum(codebook**2, axis=2)
        # Dequantize the assigned centroids once (not per batch).
        child_f32 = child_i8.reshape(K_total, DIMENSION).astype(np.float32) / i8_scale

        for start in range(0, num_records, batch_size):
            end = min(start + batch_size, num_records)
            vecs = np.array(db_mmap[start:end], dtype=np.float32)
            vecs /= np.linalg.norm(vecs, axis=1, keepdims=True) + 1e-12
            vecs = vecs @ rot_matrix

            f_ids = assign_mmap[start:end]
            residuals = vecs - child_f32[f_ids]

            # Encode each 4-dim residual chunk with its own codebook -> 16 bytes/row.
            res_sub = residuals.reshape(end - start, M_SUBSPACES, SUB_DIM)
            batch_codes = np.empty((end - start, M_SUBSPACES), dtype=np.uint8)
            for m in range(M_SUBSPACES):
                dots = res_sub[:, m, :] @ codebook[m].T
                dists = cb_norms_sq[m][None, :] - 2.0 * dots
                batch_codes[:, m] = np.argmin(dists, axis=1).astype(np.uint8)

            codes_mmap[start:end] = batch_codes

        assign_mmap.flush()
        codes_mmap.flush()

        _step(
            f"Step 7/8: encoded all {num_records} rows into {M_SUBSPACES}-byte PQ codes"
        )

        # --- Step 8: Counting Sort Disk Write ---
        # Physically group rows by child cluster so a query that probes a
        # cluster reads one contiguous block instead of scattered rows.
        # offsets[i] = where cluster i's block starts in codes/ids files.
        offsets = np.zeros(K_total + 1, dtype=np.int64)
        np.cumsum(list_counts, out=offsets[1:])

        # Child metadata record: 64B centroid + 8B offset + 4B length = 76B.
        child_dtype = np.dtype(
            [("centroid", np.int8, (64,)), ("offset", np.int64), ("length", np.int32)]
        )
        child_meta = np.zeros(K_total, dtype=child_dtype)
        child_meta["centroid"] = child_i8.reshape(K_total, DIMENSION)
        child_meta["offset"] = offsets[:-1]
        child_meta["length"] = list_counts
        child_meta.tofile(self.child_path)

        # Final on-disk layout, both sorted by cluster membership.
        codes_out = np.memmap(
            self.codes_path, dtype=np.uint8, mode="w+", shape=(num_records, M_SUBSPACES)
        )
        ids_out = np.memmap(
            self.ids_path, dtype=np.uint32, mode="w+", shape=(num_records,)
        )

        # Per-cluster write cursor; starts at each cluster's block offset.
        cursors = offsets[:-1].copy()

        for start in range(0, num_records, batch_size):
            end = min(start + batch_size, num_records)
            f_ids = np.array(assign_mmap[start:end])
            b_codes = np.array(codes_mmap[start:end])
            row_ids = np.arange(start, end, dtype=np.uint32)

            # Stable sort so each cluster's rows stay in ascending row order.
            order = np.argsort(f_ids, kind="mergesort")
            sorted_f = f_ids[order]

            # Write each cluster's slice of this batch to its block in one shot.
            unique_f, split_idx, counts = np.unique(
                sorted_f, return_index=True, return_counts=True
            )
            for u_f, s_i, cnt in zip(unique_f, split_idx, counts):
                pos = cursors[u_f]
                codes_out[pos : pos + cnt] = b_codes[order[s_i : s_i + cnt]]
                ids_out[pos : pos + cnt] = row_ids[order[s_i : s_i + cnt]]
                cursors[u_f] += cnt

        codes_out.flush()
        ids_out.flush()

        # Drop the scratch memmaps and their temp files; the index now lives
        # entirely in the sidecar files.
        del codes_out, ids_out, assign_mmap, codes_mmap, db_mmap
        os.remove(tmp_assign_path)
        os.remove(tmp_codes_path)

        _step(
            f"Step 8/8: counting-sort write done -> {self.codes_path}, "
            f"{self.ids_path}; index build complete"
        )

    # ------------------------------------------------------------------
    # 2. RETRIEVAL (Zero Cache, Strict Counting)
    # ------------------------------------------------------------------
    def retrieve_one(
        self, query: np.ndarray, skip: int, top_k: int = 10
    ) -> tuple[list[int], int, int]:
        """
        Approximate-nearest-neighbour search for a single query vector.

        `skip` is the grading knob (n_probe): larger -> more clusters
        probed -> better recall but more bytes read.

        Returns (top_k row IDs, bytes_read, dist_bytes):
          bytes_read : bytes actually pulled from disk (strictly counted).
          dist_bytes : distance_computations * 256, i.e. the "virtual"
                       comparison work the grader charges for. Ranking cost:
                       cost = bytes_read + C_COST * dist_bytes / 256.
        """
        bytes_read = 0
        dist_bytes = 0

        _t0 = time.time()

        def _step(msg):
            print(f"[retrieve] {msg} ({time.time() - _t0:.4f}s)", flush=True)

        # 1. Normalize and Rotate
        # Cosine similarity == dot product once the query is unit length.
        q = np.asarray(query, dtype=np.float32).reshape(-1)
        q_norm = q / (np.linalg.norm(q) + 1e-12)

        # Read the pre-baked bundle in one go: rotation matrix (64*64*4 =
        # 16384B) + int8 scale (4B) + PQ codebook (16*256*4*4 = 65536B).
        # Fixed offsets, so no parsing/metadata is needed.
        with open(self.rot_cb_path, "rb") as f:
            rot_buf = f.read(16384)
            scale_buf = f.read(4)
            cb_buf = f.read(65536)
        bytes_read += 16384 + 4 + 65536

        rot_matrix = np.frombuffer(rot_buf, dtype=np.float32).reshape(64, 64)
        i8_scale = np.frombuffer(scale_buf, dtype=np.float32)[0]
        codebook = np.frombuffer(cb_buf, dtype=np.float32).reshape(16, 256, 4)

        q_rot = q_norm @ rot_matrix  # query into the same space as the index
        dist_bytes += 16384  # 64 dot products of 64 dims
        _step("Step 1/7: read codebook bundle and rotated the query")

        # Derive c and R from skip (n_probe)
        n_probe = skip

        # Calculate file sizes to infer K1 and K2 without caching
        # (nothing about the index is kept between queries -- every call
        #  re-derives the layout from file sizes).
        size_super = os.path.getsize(self.super_path)
        K1 = size_super // 64  # each super centroid is 64 int8 bytes
        size_child = os.path.getsize(self.child_path)
        K_total = size_child // 76  # 64B centroid + 8B offset + 4B length
        K2 = K_total // K1

        # Search-width heuristics derived from n_probe:
        #   c = number of super clusters scanned (coarse level)
        #   R = shortlist size kept for exact re-ranking
        c = max(6, min(K1, n_probe // 4))
        R = max(100, 4 * n_probe)

        # 2. Super Centroid Scan
        # Score every coarse centroid against the query (one int8 matmul).
        with open(self.super_path, "rb") as f:
            super_buf = f.read(K1 * 64)
        super_i8 = np.frombuffer(super_buf, dtype=np.int8).reshape(K1, 64)
        bytes_read += K1 * 64
        super_scores = (super_i8 @ q_rot) * i8_scale  # dequantize then dot
        dist_bytes += K1 * 64  # K1 comparisons in the rotated space

        # Keep the c best supers (unordered; argpartition is O(n) vs sort's O(n log n)).
        top_c = np.argpartition(-super_scores, c - 1)[:c]
        _step(f"Step 2/7: scored {K1} super centroids, kept top {len(top_c)}")

        # 3. Child Centroid Scan
        # Read the 76-byte metadata blocks of the chosen supers only
        # (sorted by super ID so disk reads move forward).
        child_dtype = np.dtype(
            [("centroid", np.int8, (64,)), ("offset", np.int64), ("length", np.int32)]
        )
        child_block_bytes = K2 * 76

        c_scores_list = []
        c_offsets_list = []
        c_lengths_list = []

        fd_child = os.open(self.child_path, os.O_RDONLY)
        try:
            for s_id in np.sort(top_c):
                buf = _pread(fd_child, child_block_bytes, int(s_id) * child_block_bytes)
                bytes_read += len(buf)
                c_meta = np.frombuffer(buf, dtype=child_dtype)

                scores = (c_meta["centroid"] @ q_rot) * i8_scale
                dist_bytes += K2 * 64  # K2 child comparisons per super

                c_scores_list.append(scores)
                c_offsets_list.append(c_meta["offset"])
                c_lengths_list.append(c_meta["length"])
        finally:
            os.close(fd_child)

        all_c_scores = np.concatenate(c_scores_list)
        all_c_offsets = np.concatenate(c_offsets_list)
        all_c_lengths = np.concatenate(c_lengths_list)

        # Probe the n_probe best child lists overall (may be fewer than
        # requested when the candidate pool is small).
        actual_probe = min(n_probe, len(all_c_scores))
        top_p_idx = np.argpartition(-all_c_scores, actual_probe - 1)[:actual_probe]

        probed_offsets = all_c_offsets[top_p_idx]  # block start in codes.u8
        probed_lengths = all_c_lengths[top_p_idx]  # rows in that block
        probed_basescores = all_c_scores[
            top_p_idx
        ]  # centroid similarity (coarse score)
        _step(
            f"Step 3/7: scored {len(all_c_scores)} child centroids, "
            f"probing {len(top_p_idx)} lists"
        )

        # 4. LUT Build
        # Look-Up Table: LUT[m, k] = dot(q's m-th chunk, codebook[m][k]).
        # With 16 chunks x 256 entries this is 4096 ops instead of 256 x 64
        # per candidate, so PQ scoring becomes a cheap table lookup + add.
        lut = np.einsum("md,mkd->mk", q_rot.reshape(16, 4), codebook)
        dist_bytes += 256 * 256  # Equivalent to 256 full 64D comparisons
        _step("Step 4/7: built 16x256 PQ lookup table")

        # 5. PQ Code Scan
        cand_scores_list = []
        cand_idx_list = []  # absolute row positions in ids.u32

        # Sort lists by offset to optimize disk reads
        # (codes/ids are cluster-sorted, so ascending offsets = sequential I/O).
        sort_lists = np.argsort(probed_offsets)
        probed_offsets = probed_offsets[sort_lists]
        probed_lengths = probed_lengths[sort_lists]
        probed_basescores = probed_basescores[sort_lists]

        sub_idx = np.arange(16)
        fd_codes = os.open(self.codes_path, os.O_RDONLY)
        try:
            for off, length, base_score in zip(
                probed_offsets, probed_lengths, probed_basescores
            ):
                if length == 0:
                    continue  # empty cluster: nothing to scan
                buf = _pread(fd_codes, int(length) * 16, int(off) * 16)
                bytes_read += len(buf)
                codes = np.frombuffer(buf, dtype=np.uint8).reshape(length, 16)

                # sum the 16 LUT entries per row -> approximate residual distance
                res_scores = lut[sub_idx, codes].sum(axis=1)
                dist_bytes += length * 16

                # Final approximate score = child centroid score + residual score
                cand_scores_list.append(base_score + res_scores)
                cand_idx_list.append(np.arange(off, off + length, dtype=np.int64))
        finally:
            os.close(fd_codes)

        if not cand_scores_list:
            _step("Step 5/7: no candidate codes found; returning empty result")
            return [], int(bytes_read), int(dist_bytes)

        all_cand_scores = np.concatenate(cand_scores_list)
        all_cand_idx = np.concatenate(cand_idx_list)
        _step(f"Step 5/7: scanned PQ codes for {len(all_cand_scores)} candidates")

        # 6. Fetch Shortlist Row IDs
        # Keep the R best approximate candidates for exact re-ranking.
        actual_R = min(R, len(all_cand_scores))
        top_r_rel = np.argpartition(-all_cand_scores, actual_R - 1)[:actual_R]
        shortlist_abs_idx = all_cand_idx[top_r_rel]

        shortlist_abs_idx.sort()  # sort positions to read IDs efficiently
        r_ids = np.empty(actual_R, dtype=np.uint32)

        # ids.u32 stores original row IDs at the same positions as codes.u8.
        fd_ids = os.open(self.ids_path, os.O_RDONLY)
        try:
            for i, abs_pos in enumerate(shortlist_abs_idx):
                buf = _pread(fd_ids, 4, int(abs_pos) * 4)
                bytes_read += 4
                r_ids[i] = np.frombuffer(buf, dtype=np.uint32)[0]
        finally:
            os.close(fd_ids)

        _step(f"Step 6/7: fetched {actual_R} shortlist row IDs")

        # 7. Exact Re-ranking
        # Pull the R raw vectors and compute true cosine similarity so the
        # final ordering is exact even though candidate generation was not.
        r_ids.sort()  # sort true row IDs for forward disk seeks in the raw db
        raw_vecs = np.empty((actual_R, 64), dtype=np.float32)

        fd_db = os.open(self.db_path, os.O_RDONLY)
        try:
            for i, r_id in enumerate(r_ids):
                buf = _pread(fd_db, 256, int(r_id) * 256)
                bytes_read += 256
                raw_vecs[i] = np.frombuffer(buf, dtype=np.float32)
        finally:
            os.close(fd_db)

        norms = np.linalg.norm(raw_vecs, axis=1) + 1e-12
        exact_scores = (raw_vecs @ q_norm) / norms
        dist_bytes += actual_R * 256

        # lexsort: primary key -exact_scores (descending), tie-break by row ID.
        order = np.lexsort((r_ids, -exact_scores))[:top_k]
        result = [int(r_ids[i]) for i in order]

        _step(
            f"Step 7/7: exact re-ranked {actual_R} vectors -> returning {len(result)} IDs"
        )
        order = np.lexsort((r_ids, -exact_scores))[:top_k]
        result = [int(r_ids[i]) for i in order]

        # ADD THIS LINE:
        print(f"Top 10 True Cosine Scores: {exact_scores[order]}")
        return result, int(bytes_read), int(dist_bytes)

    def retrieve(
        self, queries: np.ndarray, skip: int, top_k: int = 10
    ) -> tuple[list[list[int]], int, int]:
        """Runs retrieve_one per query and sums the two cost counters."""
        queries = np.atleast_2d(np.asarray(queries, dtype=np.float32))
        results = []
        total_bytes_read = 0
        total_dist_bytes = 0
        for query in queries:
            result, bytes_read, dist_bytes = self.retrieve_one(query, skip, top_k)
            results.append(result)
            total_bytes_read += bytes_read
            total_dist_bytes += dist_bytes
        return results, total_bytes_read, total_dist_bytes


def fetch_sentences_by_ids(text_file_path: str, row_ids: list) -> dict:
    """
    Fetches the actual text for the given row IDs (0-indexed) in a single
    memory-safe pass. Returns a dictionary mapping {row_id: "sentence string"}.
    """
    if not os.path.exists(text_file_path):
        return {r: f"[Error: {text_file_path} not found]" for r in row_ids}

    target_ids = set(row_ids)
    results = {}

    # Track the highest ID so we can break early instead of reading the whole 20M file
    max_target = max(target_ids) if target_ids else -1

    with open(text_file_path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i in target_ids:
                results[i] = line.strip()

            # Stop reading the file entirely once we pass our highest required ID
            if i >= max_target:
                break

    return results


if __name__ == "__main__":
    import sys

    # setup the global interceptors
    _real_pread = _pread
    _real_open = open
    os_bytes_requested = 0

    def tracked_pread(fd, size, offset):
        global os_bytes_requested
        os_bytes_requested += size
        return _real_pread(fd, size, offset)

    class TrackedFile:
        def __init__(self, fd):
            self.fd = fd

        def read(self, size=-1):
            global os_bytes_requested
            buf = self.fd.read(size)
            os_bytes_requested += len(buf)
            return buf

        def write(self, data):
            return self.fd.write(data)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.fd.close()

    def tracked_open(file, mode="r", *args, **kwargs):
        fd = _real_open(file, mode, *args, **kwargs)
        if "b" in mode:
            return TrackedFile(fd)
        return fd

    # Inject trackers into the module namespace
    globals()["_pread"] = tracked_pread
    globals()["open"] = tracked_open

    # Load the real database
    db_path = sys.argv[1] if len(sys.argv) > 1 else "OpenSubtitles_en_20M_emb_64.dat"
    if not os.path.exists(db_path):
        print(f"Error: Could not find raw database '{db_path}'")
        sys.exit(1)

    needs_build = not os.path.exists(db_path + ".rot_codebook.f32")

    print("--- Initialization ---")
    t0 = time.time()
    db = VecDB(database_file_path=db_path, new_db=needs_build)
    build_time = time.time() - t0

    if needs_build:
        print(f"Build completed in {build_time:.2f} seconds.")
    else:
        print("Existing index files loaded instantly.")

    # 3. Test Retrieval and Audit Cost
    print("\n--- Testing Retrieval ---")

    # Accept a query string as the second command-line argument, or use a default
    query_text = "I am so in love with you."
    if len(sys.argv) > 2:
        query_text = sys.argv[2]

    print(f"Text Query : '{query_text}'")

    # --- Embed the text string ---
    try:
        # Attempt to use the exact model loading logic from your dataset builder
        device = _detect_device()
        model = _load_model(device)

        # Encode returns a numpy array. Ensure it is float32.
        # (If your model outputs 384D and uses a linear pooler to get 64D,
        # ensure that pooling is applied here just like in _encode_unique_embeddings)
        sample_query = model.encode(query_text, convert_to_numpy=True)

    except NameError:
        print("[Warning] _load_model() not found in this scope.")
        print(
            "[Warning] Ensure your embedding functions are imported. Using random 64D vector fallback."
        )
        rng = np.random.default_rng(999)
        sample_query = rng.standard_normal(64, dtype=np.float32)

    # Force the correct shape and type for VecDB
    sample_query = np.asarray(sample_query, dtype=np.float32).reshape(64)

    # Reset the OS tracker right before the query so we don't count the build phase or model loading
    os_bytes_requested = 0

    t1 = time.time()
    top_10_ids, bytes_read, dist_bytes = db.retrieve_one(
        sample_query, skip=128, top_k=10
    )
    retrieval_time = time.time() - t1
    cost = bytes_read + 100 * (dist_bytes / 256)

    # Fetch and print the actual text
    text_file_path = (
        "OpenSubtitles_en_20M_sorted.txt"  # Change to your actual sentences file name
    )
    sentences_map = fetch_sentences_by_ids(text_file_path, top_10_ids)

    print("\n--- Top 10 Sentences ---")
    for rank, r_id in enumerate(top_10_ids, 1):
        text = sentences_map.get(r_id, "[Text not found]")
        print(f"{rank}. [ID: {r_id}] {text}")

    print(f"\nLatency        : {retrieval_time:.4f} seconds")
    print(f"Reported bytes : {bytes_read:,}")
    print(f"Actual OS bytes: {os_bytes_requested:,}")

    if os_bytes_requested == bytes_read:
        print("AUDIT PASS: Reported bytes match OS requests exactly.")
    else:
        print("AUDIT FAIL: Mismatch between reported and actual read sizes.")

    print(f"\ndist_bytes     : {dist_bytes:,}")
    print(f"Total Cost     : {cost:,.2f} units")
