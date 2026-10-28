"""Layout constants and on-disk record formats for the index.

Everything here is a fixed property of the file format, so it is shared by
the build and retrieval code instead of being duplicated in each.
"""

import numpy as np

# --- Raw database layout -------------------------------------------------
# The raw DB file is a flat array of fixed-width records, one per vector.
DIMENSION = 64  # each embedding has 64 float32 components
FLOAT32_BYTES = np.dtype(np.float32).itemsize
ROW_BYTES = DIMENSION * FLOAT32_BYTES  # bytes per record (row) on disk

# --- Residual product quantization --------------------------------------
M_SUBSPACES = 16  # the vector is cut into 16 chunks...
SUB_DIM = DIMENSION // M_SUBSPACES  # ...of 4 dims each
PQ_CODEBOOK_SIZE = 256  # one codebook entry per chunk value
PQ_CODE_BYTES = M_SUBSPACES  # encoded residual size in bytes

# --- Grading cost weights -----------------------------------------------
C_COST = 100
FLOAT32_VECTOR_BYTES = ROW_BYTES

# --- Index sidecar files (suffixes appended to the DB path) -------------
ROT_CODEBOOK_SUFFIX = ".rot_codebook.f32"
SUPER_SUFFIX = ".super.i8"
CHILD_SUFFIX = ".child.i8"
CODES_SUFFIX = ".codes.u8"
IDS_SUFFIX = ".ids.u32"

# --- Fixed widths used to infer / index into the files ------------------
SUPER_CENTROID_BYTES = DIMENSION  # int8 centroid
ROW_ID_BYTES = np.dtype(np.uint32).itemsize

# Child list metadata: 64 B centroid + 8 B offset + 4 B length.
CHILD_DTYPE = np.dtype(
    [
        ("centroid", np.int8, (DIMENSION,)),
        ("offset", np.int64),
        ("length", np.int32),
    ]
)
CHILD_RECORD_BYTES = CHILD_DTYPE.itemsize

# Bundled rotation + scale + PQ codebook, read in one sequential pass.
ROT_MATRIX_BYTES = DIMENSION * DIMENSION * FLOAT32_BYTES
SCALE_BYTES = FLOAT32_BYTES
CODEBOOK_BYTES = M_SUBSPACES * PQ_CODEBOOK_SIZE * SUB_DIM * FLOAT32_BYTES
BUNDLE_BYTES = ROT_MATRIX_BYTES + SCALE_BYTES + CODEBOOK_BYTES
