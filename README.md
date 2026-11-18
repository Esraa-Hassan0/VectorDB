# ADB Project — Disk-Based Two-Level IVF-PQ Index

Approximate nearest-neighbour search over **20,000,000 sentence embeddings**
(64-dimensional `float32`) using a disk-resident **two-level IVF-PQ** index
with exact `float32` re-ranking.

The repository contains three things:

1. **Dataset generator** — downloads OpenSubtitles, builds the deterministic
   20M-row training set plus held-out test sets (`adb_project_generate_dataset.py`).
2. **Vector database** — an offline index builder and a zero-cache retrieval
   pipeline (`vec_db.py`, `vec_index/`).
3. **Evaluation tools** — self-auditing CLI, single-query recall check, and
   batch evaluation against exact Faiss ground truth (`eval_faiss.py`,
   `eval_test_set.py`).

Design documents live in [`docs/`](docs) (`design.tex`, `design_h.tex`,
compiled PDFs).

---

## How it works

At query time the pipeline never caches anything between queries and counts
every byte it reads:

```text
normalize query
      │
      ▼
PCA/OPQ rotate ──► score super centroids (int8) ──► score child centroids (int8)
                                                          │
                                                          ▼
                              scan 16-byte residual PQ codes of top lists
                                                          │
                                                          ▼
                              fetch shortlist row IDs (ids.u32)
                                                          │
                                                          ▼
                     read raw 256-byte vectors ──► exact cosine re-rank ──► top-k
```

- **Two-level clustering** keeps centroid scans cheap: 256 super-clusters ×
  128 child lists on the full 20M-row database.
- **Variance-balanced PCA + OPQ** rotation spreads quantization error evenly
  across the 16 four-dimensional PQ subspaces.
- **Residual product quantization** stores 16 bytes per row instead of 256.
- **Separate row IDs** mean scanning a candidate reads 16 bytes, not 20.
- **Exact re-ranking** of a shortlist restores exact cosine ordering.

### Cost model

Retrieval returns `(row_ids, bytes_read, dist_bytes)`, where `dist_bytes` is
the virtual comparison work. The evaluation cost is:

```text
cost  = bytes_read + 100 × (dist_bytes / 256)
score = 10 × log10(cost)
```

All index reads go through `vec_index/storage.py`, which allows the CLI to
verify that the reported `bytes_read` exactly matches the bytes requested from
the OS.

---

## Requirements

- Python 3.10+
- A C compiler is not required; everything is pure Python/NumPy.
- Fetching the dataset needs network access to the OPUS OpenSubtitles dump.

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt      # sentence-transformers (pulls torch, numpy)
pip install scipy faiss-cpu requests # scipy: k-means · faiss: ground truth · requests: download
```

`faiss-cpu` is only needed by the evaluation scripts. The generator auto-selects
CUDA when available (`--device cpu|cuda` overrides it).

---

## Quick start

### 1. Generate the dataset

The first run downloads `en.txt.gz` (~2.9 GB) and caches it. The training set is
fully deterministic; generated files are git-ignored.

```bash
# 20M training sentences + float32 memmap embeddings
python adb_project_generate_dataset.py --generate-train

# Held-out test set drawn from 10M sentences past the training pool
python adb_project_generate_dataset.py --generate-test \
    --test-seed 1234 --test-start 30000000 --test-size 500
```

| File | Contents |
| --- | --- |
| `OpenSubtitles_en_20M_sorted.txt` | 20,000,000 unique sentences, sorted (row `i` ↔ embedding row `i`) |
| `OpenSubtitles_en_20M_emb_64.dat` | `(20_000_000, 64)` `float32` memmap, 5.12 GB |
| `test_<seed>_<size>.txt` | Held-out sentences |
| `test_<seed>_<size>_emb_64.dat` | `(size, 64)` `float32` memmap |

Generation rules:

- Sentences are unique, at most 500 characters, and embeddings are non-zero
  with no exact bit-for-bit duplicates.
- The training pool is oversampled by 3M candidates so rejected rows can be
  backfilled; the sentence file is trimmed to exactly 20,000,000 rows.
- Test sampling starts at unique-sentence index `--test-start` (default
  30,000,000 — 10M past the training rows), takes each candidate with 10%
  probability under `--test-seed`, and additionally excludes training
  sentences and training embeddings.
- Embedding: [`minishlab/potion-base-2M`](https://huggingface.co/minishlab/potion-base-2M).
  Rows are embedded in batches and written straight to disk, so RAM stays
  bounded regardless of dataset size.

### 2. Build the index

```python
from vec_db import VecDB

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=True)
```

The builder samples rows, learns the rotation, clusters both levels, trains the
residual PQ codebook, and writes the sidecar files into `generated_index/`.
Expect roughly 2 GB of build RAM and several minutes on the full dataset.
Re-running with `new_db=False` loads the existing index instantly.

| Sidecar file | Dtype | Contents |
| --- | --- | --- |
| `*.rot_codebook.f32` | `float32` | 64×64 rotation, global int8 scale, 16×256×4 PQ codebook |
| `*.super.i8` | `int8` | `(256, 64)` super centroids |
| `*.child.i8` | structured | child centroid + list offset + list length per child |
| `*.codes.u8` | `uint8` | `(20_000_000, 16)` residual PQ codes, grouped by list |
| `*.ids.u32` | `uint32` | original row IDs parallel to `codes.u8` |

The complete index is about **403 MB** (~8% of the raw database).

### 3. Query

```python
import numpy as np
from vec_db import VecDB, fetch_sentences_by_ids

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=False)

query = np.random.randn(64).astype(np.float32)   # or embed a sentence
ids, bytes_read, dist_bytes = db.retrieve_one(query, skip=128, top_k=10)
results, total_bytes, total_dist = db.retrieve(queries, skip=128, top_k=10)

print(ids, bytes_read, dist_bytes)
texts = fetch_sentences_by_ids("OpenSubtitles_en_20M_sorted.txt", ids)
```

`skip` is the tunable `n_probe`: the number of child lists scanned. Larger
values improve recall at the cost of more I/O and distance computations.

### 4. Self-audit CLI

```bash
python vec_db.py
# or: python vec_db.py <db.dat> "<query text>" <text file> <n_probe>
```

Embeds the query with the project model, runs retrieval, prints the top 10
sentences, the latency, and compares reported `bytes_read` against the bytes
actually requested from the OS (`AUDIT PASS` / `AUDIT FAIL`).

---

## Evaluation

```bash
# Single query: recall@10 vs. exact chunked Faiss scan
python eval_faiss.py "I am so in love with you." 128 \
    OpenSubtitles_en_20M_emb_64.dat OpenSubtitles_en_20M_sorted.txt

# Batch: average recall, cost, score, latency, peak RAM, index size
python eval_test_set.py OpenSubtitles_en_20M_emb_64.dat \
    test_1234_500_emb_64.dat 128
```

| Script | Purpose |
| --- | --- |
| `python vec_db.py` | Byte-accounting self-audit |
| `eval_faiss.py` | One query: exact Faiss ground truth vs. VecDB, recall@10 and score |
| `eval_test_set.py` | Full test set: avg recall@10, cost, score, timing, peak RAM |

`eval_test_set.py` computes exact ground truth by streaming the database
through `faiss.IndexFlatIP` in 250k-row chunks, caches it in
`gt_cache_<test file>.npy`, and runs that pass in a separate process so the
memory measurement reflects only retrieval.

---

## Project layout

```text
adb_project_generate_dataset.py   dataset + held-out test generation
vec_db.py                         public VecDB entry point (also self-audit CLI)
vec_index/
  config.py                       layout constants and on-disk record formats
  storage.py                      positional I/O + optional byte-read tracker
  database.py                     VecDB facade (paths, row I/O, delegation)
  build.py                        offline 8-step index build
  search.py                       query pipeline (retrieve_one / retrieve)
  text.py                         row ID → sentence lookup
  cli.py                          self-audit demo
eval_faiss.py                     single-query evaluation vs. exact Faiss
eval_test_set.py                  batch evaluation on a held-out test set
docs/                             design documents (LaTeX + PDF)
generated_index/                  index sidecars produced by the builder
```

### Index build (8 steps)

1. Sample rows uniformly across the file.
2. Learn a variance-balanced PCA rotation, refined with OPQ.
3. Level-1 k-means → 256 super centroids.
4. Level-2 k-means → 128 child centroids per super; quantize both to int8.
5. Assign every row to its best child among the 3 nearest supers.
6. Train the residual PQ codebook on a 1M-row residual sample.
7. Encode every row's residual into 16 PQ bytes.
8. Counting-sort codes and IDs by child list onto disk for sequential scans.

### Retrieval (7 steps)

1. Normalize the query, read the rotation/codebook bundle, rotate.
2. Score super centroids, keep the top `c`.
3. Score the child centroids of those supers, probe the top `n_probe` lists.
4. Build the shared 16×256 PQ lookup table.
5. Scan PQ codes in bounded chunks and keep the best `R` candidates.
6. Fetch their row IDs from `ids.u32`.
7. Read the raw vectors, compute exact cosine similarity, return top-k.

`c` and `R` scale with `n_probe`, so a single integer controls the
recall/cost trade-off.

---

## Notes and limitations

- **No caching.** `VecDB` keeps only file paths and the query returns its own
  cost counters; all layout information is re-derived per query from file sizes.
- **Memory.** Retrieval working memory is tens of MB (well below the 200 MB
  budget); generation and indexing stream data to disk and use ~2 GB at peak.
- **Dataset files are not committed.** `*.dat*`, `*.gz`, `OpenSubtitles_en_*`,
  and `test_*_*.txt` are git-ignored — regenerate them with the script.
- **Known rough edges.** `eval_faiss.py` defaults its text path to
  `train_sentences.txt`; pass `OpenSubtitles_en_20M_sorted.txt` explicitly.
  `build_test_set(..., exclude_existing_test_files=...)` can exclude prior test
  sets but is not yet exposed as a CLI flag.
