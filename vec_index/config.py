"""Layout constants and on-disk record formats for the index.

UNIT CONVENTION (cost model): every term added to ``dist_bytes`` is written as
``number_of_comparisons * bytes_per_comparison``, where bytes_per_comparison is
the width of the STORED data one comparison touches. No term relies on "1 element
== 1 byte" any more; the widths below are the single source of truth.
"""

import numpy as np

# --- Raw database layout -------------------------------------------------
DIMENSION = 64
FLOAT32_BYTES = np.dtype(np.float32).itemsize
FLOAT16_BYTES = np.dtype(np.float16).itemsize
INT8_BYTES = np.dtype(np.int8).itemsize
ROW_BYTES = DIMENSION * FLOAT32_BYTES  # 256 B: one raw float32 vector

# --- Residual product quantization --------------------------------------
M_SUBSPACES = 16
SUB_DIM = DIMENSION // M_SUBSPACES
PQ_CODEBOOK_SIZE = 256
PQ_CODE_BYTES = M_SUBSPACES  # 1 byte per subspace

# --- Grading cost weights -----------------------------------------------
C_COST = 100
FLOAT32_VECTOR_BYTES = ROW_BYTES

# --- Bytes touched by ONE comparison, per comparison type ----------------
ROTATION_ROW_CMP_BYTES = (
    DIMENSION * FLOAT32_BYTES
)  # query . one rotation column (float32, 64-d)
INT8_CENTROID_CMP_BYTES = DIMENSION * INT8_BYTES  # int8 query . int8 centroid (64-d)
PQ_CODEWORD_CMP_BYTES = (
    SUB_DIM * FLOAT32_BYTES
)  # LUT entry: 4-d sub-query . codeword (counted as
# float32 even though stored as float16: conservative)
PQ_SCAN_CMP_BYTES = PQ_CODE_BYTES  # one PQ code (spec: M bytes)
RERANK_CMP_BYTES = ROW_BYTES  # exact float32 row
VEC8_CMP_BYTES = DIMENSION * INT8_BYTES  # int8 refine: int8 query . int8 vector (64-d)

# --- Index sidecar files -------------------------------------------------
ROT_CODEBOOK_SUFFIX = ".rot_codebook.f32"
SUPER_SUFFIX = ".super.i8"
CHILD_SUFFIX = ".child.i8"
CODES_SUFFIX = ".codes.u8"
IDS_SUFFIX = ".ids.u32"
VEC8_SUFFIX = ".vec8.i8"  # int8 copy of every (rotated, unit) vector, in list order

SUPER_CENTROID_BYTES = DIMENSION
ROW_ID_BYTES = np.dtype(np.uint32).itemsize

CHILD_DTYPE = np.dtype(
    [
        ("centroid", np.int8, (DIMENSION,)),
        ("offset", np.int64),
        ("length", np.int32),
    ]
)
CHILD_RECORD_BYTES = CHILD_DTYPE.itemsize

# Bundle: float32 rotation + float32 int8-scale + FLOAT16 PQ codebook.
ROT_MATRIX_BYTES = DIMENSION * DIMENSION * FLOAT32_BYTES
SCALE_BYTES = FLOAT32_BYTES
CODEBOOK_BYTES = M_SUBSPACES * PQ_CODEBOOK_SIZE * SUB_DIM * FLOAT16_BYTES
VEC8_SCALE_BYTES = (
    DIMENSION * FLOAT32_BYTES
)  # per-dimension int8 scale for the refine file
BUNDLE_BYTES = ROT_MATRIX_BYTES + SCALE_BYTES + CODEBOOK_BYTES + VEC8_SCALE_BYTES

# --- Build limits --------------------------------------------------------
OPQ_ITERS = 5
OPQ_KMEANS_ITERS = 10
OPQ_SAMPLE_ROWS = 200_000
RES_SAMPLE_ROWS = 1_000_000
BUILD_BATCH_SIZE = 200_000

# --- Retrieval tuning (see search.py) -----------------------------------
POOL_FACTOR = 4.0  # child-centroid pool = POOL_FACTOR * n_probe children
MIN_SUPERS = 4  # never open fewer supers than this
R_FLOOR = 100  # minimum PQ shortlist R1
# PQ shortlist R1 = max(R_FLOOR, frac(n_probe) * rows_scanned). Higher recall targets pay for a
# bigger refine shortlist; breakpoints measured on a synthetic 1M-row DB -- RE-TUNE on the real
# 20M DB with tune_knobs.py / the sweep in README_OPT.md.
R1_FRAC_PROBES = (120, 160, 300, 420)
R1_FRAC_VALUES = (0.04, 0.08, 0.08, 0.16)
R_SLOPE = 0.0
R2_FLOOR = 40  # rows that reach the exact float32 re-rank (after int8 refine)
R2_SLOPE = 0.0
SCAN_CHUNK_ROWS = 100_000
