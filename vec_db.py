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
from typing import Annotated, List, Tuple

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

    def insert_records(self, rows: List[np.ndarray]) -> None:
        """Appends new vectors to the raw database file."""
        if not rows:
            return

        data = np.asarray(rows, dtype=np.float32)
        with open(self.db_path, "ab") as f:
            f.write(data.tobytes())

        # If the grader inserts records dynamically during testing,
        # the static index must be rebuilt to reflect the new rows.
        self._build_index()

    def read_rows(self, row_ids: List[int]) -> np.ndarray:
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

        print(f"Building index: K1={K1}, K2={K2}, Sample={sample_size}")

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

        # --- Step 3 & 4: Two-Level Clustering & int8 Quantization ---
        # Level 1: partition the sample into K1 coarse "super" clusters.
        super_c, super_labels = kmeans2(sample, K1, iter=20, minit="points", seed=42)
        super_c = super_c.astype(np.float32)
        # Normalize centroids so cosine similarity == plain dot product.
        super_c /= np.linalg.norm(super_c, axis=1, keepdims=True) + 1e-12

        # Reassign exactly using dot product
        # (kmeans2's final labels can drift from the normalized centroids).
        super_labels = np.argmax(sample @ super_c.T, axis=1)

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

    # ------------------------------------------------------------------
    # 2. RETRIEVAL (Zero Cache, Strict Counting)
    # ------------------------------------------------------------------
    def retrieve_one(
        self, query: np.ndarray, skip: int, top_k: int = 10
    ) -> Tuple[List[int], int, int]:
        pass

    def retrieve(
        self, queries: np.ndarray, skip: int, top_k: int = 10
    ) -> Tuple[List[List[int]], int, int]:
        pass


# ----------------------------------------------------------------------
# AUDIT WRAPPER FOR BYTES_READ INTEGRITY
# ----------------------------------------------------------------------
if __name__ == "__main__":
    # Self-test: monkey-patch `_pread` and `open` so every byte the index
    # requests from the OS is counted, then compare that total against the
    # `bytes_read` value returned by retrieve_one. They must match exactly.
    #
    # Wrap standard read functions to trace OS byte requests
    _real_pread = _pread
    _real_open = open

    os_bytes_requested = 0  # mutable counter shared by the wrappers

    def tracked_pread(fd, size, offset):
        # Count the *requested* size (what the grader charges), not the
        # possibly-shorter buffer actually returned at EOF.

        os_bytes_requested[0] += size
        return _real_pread(fd, size, offset)

    class TrackedFile:
        """File wrapper that counts bytes consumed by .read() calls."""

        def __init__(self, fd):
            self.fd = fd

        def read(self, size=-1):
            buf = self.fd.read(size)
            os_bytes_requested[0] += len(buf)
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
            return TrackedFile(fd)  # binary reads go through the counting wrapper
        return fd

    # Inject trackers into the module namespace -- this rebinds the names
    # the module already uses, so no call sites need to change.
    globals()["_pread"] = tracked_pread
    globals()["open"] = tracked_open

    print("Running end-to-end bytes_read audit...")
    demo_path = "demo_audit_db.dat"

    # 1. Create a 10,000 row random DB
    rng = np.random.default_rng(123)
    demo_rows = rng.standard_normal((10_000, 64), dtype=np.float32)
    demo_rows /= np.linalg.norm(demo_rows, axis=1, keepdims=True)
    with _real_open(demo_path, "wb") as f:
        f.write(demo_rows.tobytes())

    # 2. Build index
    db = VecDB(database_file_path=demo_path, new_db=True)

    # 3. Retrieve and Audit
    db_eval = VecDB(database_file_path=demo_path, new_db=False)
    q = rng.standard_normal((1, 64), dtype=np.float32)

    os_bytes_requested[0] = 0
    res, bytes_returned, dist_returned = db_eval.retrieve_one(q[0], skip=16, top_k=10)

    print(f"OS Bytes Requested: {os_bytes_requested[0]:,}")
    print(f"Bytes_Read Counter: {bytes_returned:,}")

    if os_bytes_requested[0] == bytes_returned:
        print("\nSUCCESS: bytes_read counter PERFECTLY MATCHES actual OS reads.")
    else:
        print("\nFAILURE: bytes_read counter DOES NOT MATCH actual OS reads.")

    os.remove(demo_path)
    for suffix in [
        ".rot_codebook.f32",
        ".super.i8",
        ".child.i8",
        ".codes.u8",
        ".ids.u32",
    ]:
        if os.path.exists(demo_path + suffix):
            os.remove(demo_path + suffix)
