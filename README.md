# ADB Project — Disk-Based Two-Level IVF-PQ Index

Approximate nearest-neighbour search over **20,000,000 sentence embeddings**
(64-dimensional `float32`) using a disk-resident **two-level IVF-PQ** index.
The vectors are compressed with **additive two-stage 4-bit product
quantization** (8 B coarse + 8 B fine per row), and the final shortlist is
re-ranked exactly against the raw `float32` vectors.

The repository contains three things:

1. **Dataset generator** — downloads OpenSubtitles, builds the deterministic
   20M-row training set plus held-out test sets (`adb_project_generate_dataset.py`).
2. **Vector database** — an offline index builder and a zero-cache retrieval
   pipeline (`vec_db.py`, `vec_index/`).
3. **Evaluation tools** — a byte-accounting self-audit, single-query recall
   check, and batch evaluation against exact ground truth (`eval_exact.py`,
   `eval_test_set.py`).

The design document lives at [`docs/design.tex`](docs/design.tex). It explains
the build, the retrieval pipeline, the cost accounting, and the experiments
that led to the current layout.

---

## How it works

At query time the pipeline never caches anything between queries and counts
every byte it reads:

```text
normalize query
      │
      ▼
rotate (float16 PCA/OPQ) ──► score super centroids (int8)
                                      │
                                      ▼
                     score child residuals (packed int4) ──► probe P lists
                                      │
                                      ▼
                Stage A: scan 8-byte coarse 4-bit PQ codes
                                      │
                                      ▼
                Stage B: read 8-byte fine codes for survivors only
                                      │
                                      ▼
                fetch row IDs (ids.u32) ──► raw 256-byte rows
                                      │
                                      ▼
                       exact cosine re-rank ──► top-k
```

- **Two-level clustering** keeps the coarse scans cheap: 512 super-clusters ×
  128 children = 65,536 lists, about 305 rows per list on the full database.
- **Variance-balanced PCA + OPQ** rotation spreads quantization error evenly
  across the 16 four-dimensional PQ subspaces. It is refined once on the
  cluster residuals and stored as `float16`.
- **Additive two-stage PQ** replaces each 256-byte row with two 8-byte codes:
  a cheap coarse code that every candidate pays for, and a fine code that only
  the Stage A survivors read.
- **Packed `int4` child centroids** store each child as a 32-byte residual
  against its parent super instead of a full 64-byte `int8` centroid.
- **Separate code and ID streams** mean scanning a Stage A candidate reads
  8 bytes, not 12 or 16.
- **Exact re-ranking** of a capped shortlist restores exact cosine ordering.

### Cost model

Retrieval returns `(row_ids, bytes_read, dist_bytes)`, where `dist_bytes` is
the virtual comparison work. The evaluation cost is:

```text
cost  = bytes_read + 100 × (dist_bytes / 256)
score = 10 × log10(cost)
```

All index reads go through `vec_index/storage.py`, so the reported
`bytes_read` can be checked against the bytes actually requested from the OS.

---

## Requirements

- Python 3.10+
- A C compiler is not required; everything is pure Python/NumPy.
- Fetching the dataset needs network access to the OPUS OpenSubtitles dump.

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt  # sentence-transformers (pulls torch, numpy)
pip install requests             # requests: dataset download only
```

The generator auto-selects CUDA when available (`--device cpu|cuda` overrides
it).

---

## Quick start

### 1. Generate the dataset

The first run downloads `en.txt.gz` (~2.9 GB) and caches it. The training set
is fully deterministic; generated files are git-ignored.

```bash
# 20M training sentences + float32 memmap embeddings
python adb_project_generate_dataset.py --generate-train

# Held-out test set drawn from sentences past the training pool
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
  30,000,000), takes each candidate with 10% probability under `--test-seed`,
  and excludes training sentences and training embeddings.
- Embedding: [`minishlab/potion-base-2M`](https://huggingface.co/minishlab/potion-base-2M).
  Rows are embedded in batches and written straight to disk, so RAM stays
  bounded regardless of dataset size.

### 2. Build the index

```python
from vec_db import VecDB

db = VecDB(database_file_path="OpenSubtitles_en_20M_emb_64.dat", new_db=True)
```

The builder samples rows, learns the rotation, clusters both levels, trains the
two codebooks, and writes seven sidecar files into `generated_index/`. The
200 MB limit applies only to retrieval; the build streams 100k-row batches and
stays in the low single-digit GB range. Re-running with `new_db=False` loads
the existing index instantly.

| Sidecar file | Dtype | Contents |
| --- | --- | --- |
| `*.rot_codebook.f32` | mixed | `64×64` `float16` rotation (8,192 B), four `float32` scales (16 B), two `int8` `16×16×4` PQ codebooks (1,024 B each) |
| `*.super.i8` | `int8` | `(512, 64)` super centroids, re-aligned to the mean of their children |
| `*.child.i4` | `uint8` | `(65_536, 32)` child centroids as packed 4-bit residuals against their parent |
| `*.child_meta.u32` | `uint32` | `(65_536, 2)` list offset + list length per child |
| `*.codes.u8` | `uint8` | `(20_000_000, 8)` Stage A 4-bit PQ codes, grouped by list |
| `*.codes_fine.u8` | `uint8` | `(20_000_000, 8)` Stage B codes, aligned row-for-row with `codes.u8` |
| `*.ids.u32` | `uint32` | `(20_000_000,)` original row IDs, same order as the code files |

The complete index is about **403 MB** (402.7 MB measured, ~8% of the raw
database). The two code streams are 320 MB of that; the IDs add 80 MB, and
everything touched on every query — rotation, centroids, and child metadata —
is under 2.7 MB.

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

`skip` is the tunable `n_probe`: the number of child lists scanned. It is the
only knob; the beam width `c`, the Stage A survivor cap `R_coarse`, the fine
shortlist `R_fine`, the gap margins, and the candidate budget are all derived
from it. Larger values improve recall at the cost of more I/O and distance
computations.

### 4. Benchmark and self-audit

```bash
# Seven-point probe sweep against exact ground truth
python vec_db.py

# Same sweep on a different held-out test file
python vec_db.py test_5_500_emb_64.dat
```

`python vec_db.py` builds the index if needed, computes exact ground truth in a
separate process, then sweeps the submission ladder
`[30, 50, 77, 200, 650, 1400, 3500]`. It prints average recall@10, cost per
query, the score `v`, latency, and peak memory for each probe value.

For a byte-accounting audit of one text query, call the self-audit demo in
`vec_index/cli.py` directly (it is not wired to a `__main__` block):

```python
from vec_index.cli import main

main([
    "OpenSubtitles_en_20M_emb_64.dat",
    "Are you fluent in French?",
    "",
    "128",  # n_probe
])
```

It embeds the query with the project model, runs retrieval, and compares the
reported `bytes_read` against the bytes actually requested from the OS
(`AUDIT PASS` / `AUDIT FAIL`).

---

## Evaluation

```bash
# Single query: recall@10 vs. exact chunked NumPy scan
python eval_exact.py "Are you fluent in French?" 128 \
    OpenSubtitles_en_20M_emb_64.dat

# Batch: average recall, cost, score, latency, peak RAM, index size
python eval_test_set.py OpenSubtitles_en_20M_emb_64.dat \
    test_1234_500_emb_64.dat 128
```

| Script | Purpose |
| --- | --- |
| `python vec_db.py [test.dat]` | Seven-point probe sweep against exact ground truth |
| `vec_index/cli.py` (`main`) | One text query: byte-accounting self-audit |
| `eval_exact.py` | One text query: exact NumPy ground truth vs. VecDB, recall@10 and score |
| `eval_test_set.py` | Full test set: avg recall@10, cost, score, timing, peak RAM |

`eval_exact.py` takes `[query_text] [n_probe] [db_path]`. `eval_test_set.py`
computes exact ground truth by streaming the database in 250k-row chunks using
NumPy, caches it in `gt_cache_<test file>.npy`, and runs that pass in a separate
process so the memory measurement reflects only retrieval.

---

## Project layout

```text
adb_project_generate_dataset.py   dataset + held-out test generation
vec_db.py                         public VecDB facade + probe-sweep benchmark
vec_index/
  config.py                       layout constants and on-disk record formats
  storage.py                      positional I/O + optional byte-read tracker
  build.py                        offline 8-step index build
  search.py                       query pipeline (retrieve_one / retrieve)
  text.py                         row ID → sentence lookup
  cli.py                          one-query byte-accounting self-audit
eval_exact.py                     single-query evaluation vs. exact search
eval_test_set.py                  batch evaluation on a held-out test set
docs/                             design.tex (LaTeX source)
generated_index/                  seven index sidecars produced by the builder
```

### Index build (8 steps)

1. Sample 3M rows uniformly across the file and L2-normalize them.
2. Learn a variance-balanced PCA rotation and refine it with OPQ on a 200k-row
   subsample.
3. Level-1 spherical k-means → 512 super centroids; level-2 spherical k-means
   → 128 children per super (65,536 lists). Re-align each super to the mean of
   its children.
4. Quantize both levels to `int8` with a provisional global scale.
5. Assign every row to its best child among the **6** nearest supers (768
   candidate children per row), and collect a uniform 500k-row residual sample.
6. Run residual-OPQ, re-quantize supers to `int8`, pack children as `int4`
   residuals, train Stage A and then Stage B on its exact residual, and round
   the rotation to `float16`.
7. Encode every row twice into 8 + 8 bytes of 4-bit PQ codes.
8. Counting-sort the coarse codes, fine codes, and row IDs by child list onto
   disk for sequential scans.

### Retrieval (7 steps)

1. Normalize the query, read the 10,256-byte rotation/scales/codebook bundle,
   and rotate.
2. Score all 512 super centroids, keep the top `c`, and apply gap pruning for
   small `n_probe`.
3. Reconstruct and score the children of the surviving supers, keep the top
   `n_probe` lists, read their metadata, and enforce the soft candidate budget.
4. Build the two shared `16×16` lookup tables (one per PQ stage).
5. Stage A: scan `codes.u8` in chunks of at most 200k rows and keep
   `R_coarse` survivors.
6. Stage B: read the fine codes of the survivors, rescore, and keep at most
   `R_fine ≤ 2,048` rows.
7. Fetch the shortlist IDs, read the raw vectors, compute exact cosine
   similarity, and return the top-k with ties broken by lowest row ID.

`c`, `R_coarse`, and `R_fine` scale with `n_probe`, so a single integer controls
the recall/cost trade-off.

---

## Notes and limitations

- **No caching.** `VecDB` keeps only file paths and each query returns its own
  cost counters; all layout information is re-derived per query from file sizes.
- **Memory.** Measured retrieval peak RSS is roughly 30–40 MB across the probe
  ladder, well below the 200 MB budget. Generation and indexing stream data to
  disk and use a few GB at peak.
- **Dataset files are not committed.** `*.dat*`, `*.gz`, `OpenSubtitles_en_*`,
  and `test_*_*.txt` are git-ignored — regenerate them with the script.
- **Recall numbers need the raw database.** `eval_exact.py`,
  `eval_test_set.py`, and `python vec_db.py` all need the 5.12 GB
  `OpenSubtitles_en_20M_emb_64.dat` to compute exact ground truth. The index
  sidecars alone are enough to run retrieval, but not to measure recall.
- **Known rough edges.** The usage comment at the top of `eval_exact.py` still
  mentions a fourth `text_path` argument that the script ignores. The
  `build_test_set(..., exclude_existing_test_files=...)` option can exclude
  prior test sets but is not yet exposed as a CLI flag.

---

## Graph index (current default)

The default index is now a disk-resident **proximity graph** (see `docs/design.tex`).
`VecDB._build_index()` builds it; `retrieve_one()` uses it whenever
`generated_index/<db>.g_meta.bin` exists and falls back to the old IVF-PQ path otherwise
(`VecDB._build_ivf_index()` still builds the old index).

Files written to `generated_index/` (about 3.9 GB for 20M rows):
`.g_meta.bin`, `.g_vec8.i8`, `.g_nbr.u32`, `.g_ids.u32`, `.g_entry1.i8`, `.g_entry2.i8`, `.g_seed.u32`.
Upload all seven; the meta file is written last, so an interrupted build is not mistaken for a finished one.

```bash
python -c "from vec_db import VecDB; VecDB('OpenSubtitles_en_20M_emb_64.dat', new_db=True)"   # build
python tune_graph.py OpenSubtitles_en_20M_emb_64.dat test_1234_500_emb_64.dat                 # sweep + pick 7 knobs
```

The second argument of `retrieve_one` / `retrieve` is the **beam width L** (>= 10).
Build quality knobs are the constants at the top of `vec_index/graph_build.py`
(`POOL_CLUSTERS`, `NND_ROUNDS`, `M_CAND`, `R_FWD`, `R_MAX`); search constants are at the top of
`vec_index/graph_search.py` (`BAND_Z`, `DEADLINE_S`).
