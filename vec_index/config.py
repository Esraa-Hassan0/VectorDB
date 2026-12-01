"""Layout constants and on-disk record formats for the 2-level IVF-PQ index.

Everything here is a fixed property of the file format, so it is shared by
the build and retrieval code instead of being duplicated in each.
"""

import numpy as np

# --- Raw database layout -------------------------------------------------
# The raw DB file is a flat array of fixed-width records, one per vector.
DIMENSION = 64  # each embedding has 64 float32 components
FLOAT32_BYTES = np.dtype(np.float32).itemsize
FLOAT16_BYTES = np.dtype(np.float16).itemsize
ROW_BYTES = DIMENSION * FLOAT32_BYTES  # bytes per record (row) on disk

# --- Residual product quantization (Additive 2-stage PQ16x4: 8 B + 8 B) --
M_SUBSPACES = 16  # the vector is cut into 16 chunks...
SUB_DIM = DIMENSION // M_SUBSPACES  # ...of 4 dims each
PQ_BITS = 4  # 4 bits per subspace -> 16 codewords/subspace
PQ_CODEBOOK_SIZE = 1 << PQ_BITS  # 16 codebook entries per chunk
PQ_CODE_BYTES = (M_SUBSPACES * PQ_BITS) // 8  # 8 packed bytes per stage

# --- Grading cost weights -----------------------------------------------
C_COST = 100
FLOAT32_VECTOR_BYTES = ROW_BYTES

# --- Index sidecar files (suffixes appended to the DB path) -------------
ROT_CODEBOOK_SUFFIX = ".rot_codebook.f32"
SUPER_SUFFIX = ".super.i8"
CHILD_SUFFIX = ".child.i4"
CHILD_META_SUFFIX = ".child_meta.u32"
CODES_SUFFIX = ".codes.u8"
CODES_FINE_SUFFIX = ".codes_fine.u8"
IDS_SUFFIX = ".ids.u32"

# --- Fixed widths used to infer / index into the files ------------------
SUPER_CENTROID_BYTES = DIMENSION  # 64 B int8 super centroid
CHILD_CENTROID_BYTES = DIMENSION // 2  # 32 B int4 residual child centroid
ROW_ID_BYTES = np.dtype(np.uint32).itemsize

# Separate child list metadata: 4 B uint32 offset + 4 B uint32 length (8 B),
# read only for the P probed lists rather than all c * K2 candidate children.
CHILD_META_DTYPE = np.dtype(
    [
        ("offset", np.uint32),
        ("length", np.uint32),
    ]
)
CHILD_META_BYTES = CHILD_META_DTYPE.itemsize

# Bundled rotation (float16) + 4 scales (float32) + 2 int8 PQ16x4 codebooks:
#   8,192 B (float16 rot) + 16 B (super/child/cb1/cb2 scales)
#   + 1,024 B (coarse cb int8) + 1,024 B (fine cb int8) = 10,256 B total.
ROT_MATRIX_BYTES = DIMENSION * DIMENSION * FLOAT16_BYTES  # 8,192 B
SCALE_BYTES = FLOAT32_BYTES  # 4 B per float32 scale
CODEBOOK_BYTES = M_SUBSPACES * PQ_CODEBOOK_SIZE * SUB_DIM  # 1,024 B per stage (int8)
BUNDLE_BYTES = ROT_MATRIX_BYTES + 4 * SCALE_BYTES + 2 * CODEBOOK_BYTES

# OPQ training limits
OPQ_ITERS = 5
OPQ_KMEANS_ITERS = 10
OPQ_SAMPLE_ROWS = 200_000

# Rows processed per pass while assigning, encoding and writing the index;
# bounds peak build memory comfortably under 8 GB RAM.
BUILD_BATCH_SIZE = 100_000

# ======================================================================
# Graph index (Sign-FWHT int4 navigation graph + exact band re-rank)
# ======================================================================
G_META_SUFFIX = ".g_meta.bin"      # header + signs + mean + levels + scales
G_VEC4_SUFFIX = ".g_vec4.i4"       # (N, 32) packed 4-bit Lloyd-Max vectors, cluster-sorted
G_VEC8_SUFFIX = ".g_vec8.i8"       # legacy (N, 64) int8 scalar-quantised vectors
G_NBR_SUFFIX = ".g_nbr.u32"        # (N, R) uint32 neighbour lists, 0xFFFFFFFF = empty slot
G_IDS_SUFFIX = ".g_ids.u32"        # (N,) internal position -> original DB row id
G_ENTRY1_SUFFIX = ".g_entry1.i4"   # (G, 32) level-1 entry centroids, packed int4
G_ENTRY2_SUFFIX = ".g_entry2.i4"   # (G*S, 32) level-2 entry centroids, packed int4
G_ENTRY1_V1_SUFFIX = ".g_entry1.i8"
G_ENTRY2_V1_SUFFIX = ".g_entry2.i8"
G_SEED_SUFFIX = ".g_seed.u32"      # (G*S,) seed node (internal id) of each level-2 cell

G_SUFFIXES = (
    G_META_SUFFIX, G_VEC4_SUFFIX, G_NBR_SUFFIX, G_IDS_SUFFIX,
    G_ENTRY1_SUFFIX, G_ENTRY2_SUFFIX, G_SEED_SUFFIX,
)
G_LEGACY_SUFFIXES = (
    G_META_SUFFIX, G_VEC8_SUFFIX, G_NBR_SUFFIX, G_IDS_SUFFIX,
    G_ENTRY1_V1_SUFFIX, G_ENTRY2_V1_SUFFIX, G_SEED_SUFFIX,
)

G_EMPTY = np.uint32(0xFFFFFFFF)
G_VEC4_BYTES = DIMENSION // 2      # 32 B packed int4 per vector
G_INT4_LEVELS = 16
# Legacy v1 meta: float32[64] vector scales, float32 entry scale, uint32[4] (N, R, G, S)
G_META_FLOATS = DIMENSION + 1
G_META_BYTES = 4 * (G_META_FLOATS + 4)
# V2 meta: int8[64] signs (64 B) + float32[64] mu (256 B) + float32[16] levels (64 B)
#        + float32[2] (e_scale, sigma) (8 B) + uint32[4] (N, R, G, S) (16 B) = 408 B
G_META_V2_BYTES = DIMENSION + DIMENSION * 4 + G_INT4_LEVELS * 4 + 2 * 4 + 4 * 4
