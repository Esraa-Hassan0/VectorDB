from __future__ import annotations
import os
import numpy as np
from . import build, search
from .config import (
    CHILD_SUFFIX,
    CODES_SUFFIX,
    DIMENSION,
    IDS_SUFFIX,
    ROT_CODEBOOK_SUFFIX,
    ROW_BYTES,
    SUPER_SUFFIX,
    VEC8_SUFFIX,
)
from .storage import pread


class VecDB:
    def __init__(
        self,
        database_file_path="OpenSubtitles_en_20M_emb_64.dat",
        index_file_path=None,
        new_db=True,
    ):
        self.db_path = database_file_path
        base = index_file_path if index_file_path is not None else database_file_path
        base = os.path.join("generated_index", os.path.basename(base))
        self.rot_cb_path = base + ROT_CODEBOOK_SUFFIX
        self.super_path = base + SUPER_SUFFIX
        self.child_path = base + CHILD_SUFFIX
        self.codes_path = base + CODES_SUFFIX
        self.ids_path = base + IDS_SUFFIX
        self.vec8_path = base + VEC8_SUFFIX
        if new_db:
            self._build_index()

    def _get_num_records(self):
        return os.path.getsize(self.db_path) // ROW_BYTES

    def _build_index(self):
        build.build_index(self)

    def retrieve_one(self, query, skip, top_k=10):
        return search.retrieve_one(self, query, skip, top_k)

    def retrieve(self, queries, skip, top_k=10):
        return search.retrieve(self, queries, skip, top_k)
