# ADB Project — Disk-Based Two-Level IVF-PQ Index

Approximate nearest-neighbor search over **20,000,000 sentence embeddings** using a disk-resident two-level IVF-PQ index.

The vectors are 64-dimensional `float32` embeddings. They are compressed with additive two-stage 4-bit product quantization: 8 bytes for the coarse code and 8 bytes for the fine code per row. The final shortlist is re-ranked exactly against the raw `float32` vectors.

The repository contains three main components:

1. **Dataset generation** — Downloads OpenSubtitles and builds the deterministic 20M-row training set plus held-out test sets with `adb_project_generate_dataset.py`.
2. **Vector database** — Builds the offline index and provides a zero-cache retrieval pipeline through `vec_db.py` and `vec_index/`.
3. **Evaluation tools** — Provides byte-accounting self-audits, single-query recall checks, and batch evaluation against exact ground truth.

The design document is available at [`docs/design.tex`](docs/design.tex). It describes the index build, retrieval pipeline, cost accounting, and experiments behind the current layout.

## Contents

- [How the index works](#how-the-index-works)
- [Requirements](#requirements)
- [Local quick start](#local-quick-start)
  - [Generate the dataset](#1-generate-the-dataset)
  - [Build the index](#2-build-the-index)
  - [Run a query](#3-run-a-query)
  - [Benchmark and self-audit](#4-benchmark-and-self-audit)
- [Evaluation](#evaluation)
- [Run the project on an AWS Ubuntu instance](#run-the-project-on-an-aws-ubuntu-instance)
  - [Recommended instance and storage](#recommended-instance-and-storage)
  - [Create the AWS account and budget](#1-create-the-aws-account-and-budget)
  - [Launch the EC2 instance](#2-launch-the-ec2-instance)
  - [Connect to the instance](#3-connect-to-the-instance)
  - [Install dependencies](#4-install-dependencies)
  - [Generate the database and test set](#5-generate-the-database-and-test-set)
  - [Build and benchmark the index](#6-build-and-benchmark-the-index)
  - [Stop or terminate the instance](#7-stop-or-terminate-the-instance)
- [Project layout](#project-layout)
- [Index build steps](#index-build-steps)
- [Retrieval steps](#retrieval-steps)
- [Notes and limitations](#notes-and-limitations)

## How the index works

At query time, the pipeline does not cache data between queries. It counts every byte read from storage.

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

- **Two-level clustering** uses 512 super-clusters and 128 children per super, producing 65,536 lists. The full database contains about 305 rows per list.
- **Variance-balanced PCA and OPQ** spread quantization error across the 16 four-dimensional PQ subspaces. The rotation is refined once on cluster residuals and stored as `float16`.
- **Additive two-stage PQ** replaces each 256-byte row with two 8-byte codes. Every candidate pays the cost of the coarse code, while the fine code is read only for Stage A survivors.
- **Packed `int4` child centroids** store each child as a 32-byte residual against its parent super instead of storing a full 64-byte `int8` centroid.
- **Separate code and ID streams** allow a Stage A scan to read 8 bytes per candidate rather than 12 or 16 bytes.
- **Exact re-ranking** restores exact cosine ordering for the capped shortlist.

### Cost model

Retrieval returns `(row_ids, bytes_read, dist_bytes)`, where `dist_bytes` represents virtual comparison work. The evaluation cost is calculated as follows:

```text
cost  = bytes_read + 100 × (dist_bytes / 256)
score = 10 × log10(cost)
```

All index reads go through `vec_index/storage.py`. The reported `bytes_read` can therefore be checked against the bytes requested from the operating system.

## Requirements

- Python 3.10 or newer.
- A C compiler is not required. The project uses pure Python and NumPy for the index pipeline.
- Network access is required to download the OPUS OpenSubtitles dump and the embedding model.
- The full dataset and index require substantial disk space. See the [AWS deployment guide](#run-the-project-on-an-aws-ubuntu-instance) for a recommended configuration.

Create a virtual environment and install the project dependencies:

```bash
python -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
pip install requests  # Required for dataset downloads
```

The dataset generator automatically selects CUDA when available. Use `--device cpu` or `--device cuda` to override the selection.

## Local quick start

### 1. Generate the dataset

The first run downloads `en.txt.gz`, which is approximately 2.9 GB, and caches it locally. The training set is deterministic, and generated files are git-ignored.

```bash
# Generate 20M training sentences and float32 memmap embeddings.
python adb_project_generate_dataset.py --generate-train

# Generate a held-out test set from sentences beyond the training pool.
python adb_project_generate_dataset.py --generate-test \
    --test-seed 1234 \
    --test-start 30000000 \
    --test-size 500
```

The generator produces the following files:

| File                              | Contents                                                                        |
| --------------------------------- | ------------------------------------------------------------------------------- |
| `OpenSubtitles_en_20M_sorted.txt` | 20,000,000 unique sentences, sorted so row `i` corresponds to embedding row `i` |
| `OpenSubtitles_en_20M_emb_64.dat` | `(20_000_000, 64)` `float32` memmap, approximately 5.12 GB                      |
| `test_<seed>_<size>.txt`          | Held-out test sentences                                                         |
| `test_<seed>_<size>_emb_64.dat`   | `(size, 64)` `float32` memmap for the held-out test set                         |

Generation rules:

- Sentences are unique, contain at most 500 characters, and have non-zero embeddings with no exact bit-for-bit duplicates.
- The training pool is oversampled by 3M candidates so rejected rows can be backfilled. The sentence file is trimmed to exactly 20,000,000 rows.
- Test sampling starts at the unique-sentence index specified by `--test-start`, which defaults to 30,000,000. Candidates are selected with 10% probability under `--test-seed`.
- Test sentences and embeddings are excluded from the training set.
- Embeddings use [`minishlab/potion-base-2M`](https://huggingface.co/minishlab/potion-base-2M).
- Rows are embedded in batches and written directly to disk, so RAM usage remains bounded by the batch size rather than the dataset size.

### 2. Build the index

Build a new index with:

```python
from vec_db import VecDB

VecDB(
    database_file_path="OpenSubtitles_en_20M_emb_64.dat",
    new_db=True,
)
```

The builder samples rows, learns the rotation, clusters both levels, trains the two codebooks, and writes seven sidecar files into `generated_index/`.

The 200 MB memory limit applies only to retrieval. The index build streams 100k-row batches and normally stays in the low single-digit GB range. Re-running with `new_db=False` loads an existing index without rebuilding it.

| Sidecar file         | Dtype    | Contents                                                                                 |
| -------------------- | -------- | ---------------------------------------------------------------------------------------- |
| `*.rot_codebook.f32` | Mixed    | `64×64` `float16` rotation, four `float32` scales, and two `int8` `16×16×4` PQ codebooks |
| `*.super.i8`         | `int8`   | `(512, 64)` super centroids, re-aligned to the mean of their children                    |
| `*.child.i4`         | `uint8`  | `(65_536, 32)` child centroids stored as packed 4-bit residuals against their parent     |
| `*.child_meta.u32`   | `uint32` | `(65_536, 2)` list offset and list length for each child                                 |
| `*.codes.u8`         | `uint8`  | `(20_000_000, 8)` Stage A 4-bit PQ codes grouped by list                                 |
| `*.codes_fine.u8`    | `uint8`  | `(20_000_000, 8)` Stage B codes aligned row-for-row with `codes.u8`                      |
| `*.ids.u32`          | `uint32` | `(20_000_000,)` original row IDs in the same order as the code files                     |

The complete index is about **403 MB**. The measured size is approximately 402.7 MB, or about 8% of the raw database. The two code streams account for 320 MB, and the IDs account for 80 MB. All data touched by every query—the rotation, centroids, and child metadata—fits within approximately 2.7 MB.

### 3. Run a query

```python
import numpy as np
from vec_db import VecDB, fetch_sentences_by_ids

db = VecDB(
    database_file_path="OpenSubtitles_en_20M_emb_64.dat",
    new_db=False,
)

query = np.random.randn(64).astype(np.float32)  # Or use an embedded sentence.
ids, bytes_read, dist_bytes = db.retrieve_one(
    query,
    skip=128,
    top_k=10,
)

print(ids, bytes_read, dist_bytes)
texts = fetch_sentences_by_ids(
    "OpenSubtitles_en_20M_sorted.txt",
    ids,
)
```

`skip` is the tunable `n_probe`: the number of child lists scanned. It is the only direct retrieval parameter. The beam width `c`, Stage A survivor cap `R_coarse`, fine shortlist `R_fine`, gap margins, and candidate budget are derived from it.

Larger values generally improve recall at the cost of more I/O and more distance computations.

### 4. Benchmark and self-audit

Run the seven-point probe sweep against exact ground truth:

```bash
python vec_db.py
```

Run the same sweep against a different held-out test file:

```bash
python vec_db.py test_5_500_emb_64.dat
```

`python vec_db.py` builds the index when needed, computes exact ground truth in a separate process, and sweeps the submission ladder:

```text
[33, 50, 77, 200, 650, 1400, 3500]
```

For each probe value, it reports average recall@10, cost per query, score `v`, latency, and peak memory.

For a byte-accounting audit of one text query, call the self-audit demo in `vec_index/cli.py` directly. It is not wired to a `__main__` block:

```python
from vec_index.cli import main

main([
    "OpenSubtitles_en_20M_emb_64.dat",
    "Are you fluent in French?",
    "",
    "128",  # n_probe
])
```

The command embeds the query with the project model, runs retrieval, and compares the reported `bytes_read` with the bytes actually requested from the operating system. It reports either `AUDIT PASS` or `AUDIT FAIL`.

## Evaluation

Run a single-query evaluation against an exact chunked NumPy scan:

```bash
python eval_exact.py \
    "Are you fluent in French?" \
    128 \
    OpenSubtitles_en_20M_emb_64.dat
```

Run batch evaluation on a held-out test set:

```bash
python eval_test_set.py \
    OpenSubtitles_en_20M_emb_64.dat \
    test_1234_500_emb_64.dat \
    128
```

| Script                        | Purpose                                                                                  |
| ----------------------------- | ---------------------------------------------------------------------------------------- |
| `python vec_db.py [test.dat]` | Seven-point probe sweep against exact ground truth                                       |
| `vec_index/cli.py` (`main`)   | Byte-accounting self-audit for one text query                                            |
| `eval_exact.py`               | Single text query evaluated against exact search, including recall@10 and score          |
| `eval_test_set.py`            | Full test set evaluation, including average recall@10, cost, score, timing, and peak RAM |

`eval_exact.py` accepts `[query_text] [n_probe] [db_path]`.

`eval_test_set.py` computes exact ground truth by streaming the database in 250k-row chunks with NumPy. It caches the result in `gt_cache_<test file>.npy` and runs the exact-ground-truth pass in a separate process so the memory measurement reflects retrieval only.

## Run the project on an AWS Ubuntu instance

This section describes one way to generate the dataset, build the index, and run the benchmark on an AWS EC2 Ubuntu instance.

### Recommended instance and storage

Use the following starting configuration:

- **Instance:** `m7i-flex.large`
- **Memory:** 8 GB RAM
- **vCPU:** 2 vCPUs
- **Operating system:** Ubuntu Server 24.04 LTS
- **Storage:** 100 GB `gp3` EBS volume
- **Region:** `us-east-1` (US East, N. Virginia)

The raw database is approximately 5.1 GB. Dataset generation uses temporary files and several GB of working memory. The final index is approximately 403 MB, but the complete workflow also needs space for downloads, Python packages, logs, swap, and generated test files. A 100 GB volume leaves working room for the full process.

Generation and index building may take many hours. Instance availability, pricing, free-tier eligibility, and account credits vary by account and region. Check the current AWS pricing and billing pages before starting the job.

### 1. Create the AWS account and budget

If you do not already have an AWS account:

1. Open [aws.amazon.com/free](https://aws.amazon.com/free) and click **Create a Free Account**.
2. Enter an email address and password.
3. Verify the email address.
4. Add a phone number and payment card if AWS requests them for account verification.
5. Select the free plan when AWS asks you to choose a support plan.
6. Sign in to the AWS Management Console.
7. Search for **Budgets**.
8. Choose **Create budget**.
9. Select **Use a template → Monthly cost budget**.
10. Enter your email address and create the budget.

Select the **US East (N. Virginia), `us-east-1`** region from the region selector in the top-right corner of the console.

### 2. Launch the EC2 instance

1. Open **EC2** in the AWS console.
2. Click **Launch instance**.
3. Set the instance name to `adb-graph`.
4. Select **Ubuntu Server 24.04 LTS** as the application image.
5. Select `m7i-flex.large` as the instance type. If it is unavailable, choose an equivalent instance with at least 8 GB RAM and 2 vCPUs.
6. Under **Key pair**, choose **Create new key pair**.
7. Name the key pair `adbkey`.
8. Select **RSA** as the key pair type and `.pem` as the private key format.
9. Download the key once and store it securely. AWS does not provide the same private key again.
10. Under **Network settings**, allow SSH traffic. **My IP** is safer when your public IP is stable. **Anywhere** is simpler but exposes SSH to the public internet.
11. Under **Configure storage**, change the root volume to **100 GiB** and select `gp3`.
12. Click **Launch instance**.
13. Open **Instances**, wait until the instance state is **Running**, and copy its **Public IPv4 DNS** value.

The public DNS value looks similar to:

```text
ec2-1-2-3-4.compute-1.amazonaws.com
```

### 3. Connect to the instance

Place `adbkey.pem` in a secure directory on your own computer. Open a terminal in that directory and connect with SSH:

```bash
ssh -i adbkey.pem ubuntu@<YOUR-PUBLIC-DNS>
```

Replace `<YOUR-PUBLIC-DNS>` with the Public IPv4 DNS copied from the EC2 console.

On Linux or macOS, restrict the private key permissions before connecting:

```bash
chmod 400 adbkey.pem
```

On Windows, if SSH reports that the key permissions are too open, run this command in PowerShell:

```powershell
icacls adbkey.pem /inheritance:r /grant:r "$($env:USERNAME):R"
```

After connecting, clone the repository on the server. Replace the placeholder with the actual repository URL:

```bash
git clone <YOUR-REPOSITORY-URL> ADB-project
cd ADB-project
```

If you are uploading a ZIP archive instead, copy it to the instance with `scp` from your local computer:

```bash
scp -i adbkey.pem ADB-project.zip ubuntu@<YOUR-PUBLIC-DNS>:~
```

You can then extract it on the instance during setup.

### 4. Install dependencies

Run the following commands on the EC2 instance:

```bash
sudo apt update
sudo apt install -y tmux python3-venv python3-pip unzip htop
```

Create an 8 GB swap file. The dataset generator keeps a hash set and sentence list for 20M rows in memory, so swap provides additional protection against an out-of-memory failure:

```bash
sudo fallocate -l 8G /swapfile
sudo chmod 600 /swapfile
sudo mkswap /swapfile
sudo swapon /swapfile
```

If the project was uploaded as a ZIP archive, extract it and enter the project directory:

```bash
unzip ADB-project.zip
cd ADB-project
```

If the archive extracts into a nested directory, change into that directory instead.

Create and activate a virtual environment:

```bash
python3 -m venv ~/venv
source ~/venv/bin/activate
```

Install the runtime dependencies:

```bash
pip install numpy scipy scikit-learn pandas requests model2vec
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install sentence-transformers
```

Start a `tmux` session before running long jobs. The process continues if your SSH connection drops:

```bash
tmux new -s adb
```

Inside the `tmux` session, activate the environment and enter the project directory again:

```bash
source ~/venv/bin/activate
cd ~/ADB-project
```

Detach from the session without stopping the process with **Ctrl+B**, then **D**. Reconnect later and reattach with:

```bash
tmux attach -t adb
```

You can monitor CPU, memory, and swap usage with:

```bash
htop
```

### 5. Generate the database and test set

Run this command inside the `tmux` session:

```bash
python adb_project_generate_dataset.py \
    --generate-train \
    --generate-test \
    --test-seed 1234 \
    --test-start 30000000 \
    --test-size 500 \
    2>&1 | tee gen.log
```

This downloads the OpenSubtitles dump, embeds 20M sentences, and writes:

- `OpenSubtitles_en_20M_sorted.txt`
- `OpenSubtitles_en_20M_emb_64.dat`
- `test_1234_500.txt`
- `test_1234_500_emb_64.dat`

The download and embedding process may take many hours on a small CPU instance. Keep the process inside `tmux` until it finishes.

### 6. Build and benchmark the index

Build the index with unbuffered Python output so progress is written to `build.log` immediately:

```bash
python -u -c \
    "from vec_db import VecDB; VecDB('OpenSubtitles_en_20M_emb_64.dat', new_db=True)" \
    2>&1 | tee build.log
```

After the build completes, run the held-out benchmark:

```bash
python vec_db.py test_1234_500_emb_64.dat
```

You can also run the single-query evaluation:

```bash
python eval_exact.py \
    "Are you fluent in French?" \
    128 \
    OpenSubtitles_en_20M_emb_64.dat
```

The generated index sidecars are written to `generated_index/`. The log files `gen.log` and `build.log` contain the output from the long-running generation and build steps.

### 7. Stop or terminate the instance

When the work is complete, stop the instance in the EC2 console to avoid ongoing compute charges. EBS storage charges usually continue while the instance is stopped because the volume is retained.

Terminate the instance only after copying any results, logs, or generated files that you need. Termination deletes the instance and may delete its root volume.

## Project layout

```text
adb_project_generate_dataset.py   Dataset and held-out test generation
vec_db.py                         Public VecDB facade and probe-sweep benchmark
vec_index/
  config.py                       Layout constants and on-disk record formats
  storage.py                      Positional I/O and optional byte-read tracker
  build.py                         Offline eight-step index build
  search.py                        Query pipeline: retrieve_one / retrieve
  text.py                          Row ID to sentence lookup
  cli.py                           One-query byte-accounting self-audit
eval_exact.py                     Single-query evaluation against exact search
eval_test_set.py                  Batch evaluation on a held-out test set
docs/                             Design document source: design.tex
generated_index/                  Seven index sidecars produced by the builder
```

## Index build steps

1. Sample 3M rows uniformly across the file and L2-normalize them.
2. Learn a variance-balanced PCA rotation and refine it with OPQ on a 200k-row subsample.
3. Run level-1 spherical k-means to create 512 super centroids. Run level-2 spherical k-means to create 128 children per super, producing 65,536 lists. Re-align each super to the mean of its children.
4. Quantize both levels to `int8` with a provisional global scale.
5. Assign every row to its best child among the six nearest supers, using 768 candidate children per row. Collect a uniform 500k-row residual sample.
6. Run residual OPQ, re-quantize supers to `int8`, pack children as `int4` residuals, train Stage A, train Stage B on its exact residual, and round the rotation to `float16`.
7. Encode every row twice into 8-byte 4-bit PQ codes.
8. Counting-sort the coarse codes, fine codes, and row IDs by child list onto disk for sequential scans.

## Retrieval steps

1. Normalize the query, read the 10,256-byte rotation, scales, and codebook bundle, and rotate the query.
2. Score all 512 super centroids, keep the top `c`, and apply gap pruning for small `n_probe` values.
3. Reconstruct and score the children of the surviving supers. Keep the top `n_probe` lists, read their metadata, and enforce the soft candidate budget, capped at 950k rows at the top probe.
4. Build the two shared `16×16` lookup tables, one for each PQ stage.
5. Scan `codes.u8` in chunks of at most 200k rows. Coalesce physically adjacent lists into single reads and keep `R_coarse` survivors.
6. Read the fine codes for the survivors, rescore them, and keep at most `R_fine ≤ 2,048` rows.
7. Fetch the shortlist IDs, read the raw vectors, compute exact cosine similarity, and return the top-k results. Ties are broken by the lowest row ID. Exact re-ranking runs in best-first chunks. If the machine stalls, the query stops early at soft 2.0-second and hard 2.5-second deadlines instead of exceeding the 3-second grading limit.

The values of `c`, `R_coarse`, and `R_fine` scale with `n_probe`, so one integer controls the recall and cost trade-off.

## Notes and limitations

- **No caching:** `VecDB` keeps only file paths. Each query returns its own cost counters, and layout information is re-derived from file sizes.
- **Memory:** Measured retrieval peak RSS is approximately 30–40 MB across the probe ladder, below the 200 MB budget. Dataset generation and indexing stream data to disk and use a few GB at peak.
- **Generated files are not committed:** `*.dat*`, `*.gz`, `OpenSubtitles_en_*`, and `test_*_*.txt` are git-ignored and must be regenerated with the dataset script.
- **Recall evaluation requires the raw database:** `eval_exact.py`, `eval_test_set.py`, and `python vec_db.py` need the 5.12 GB `OpenSubtitles_en_20M_emb_64.dat` file to compute exact ground truth. The index sidecars alone are enough for retrieval but not for recall measurement.
- **Known rough edge:** The usage comment at the top of `eval_exact.py` still mentions a fourth `text_path` argument that the script ignores.
- **Known rough edge:** The `build_test_set(..., exclude_existing_test_files=...)` option can exclude prior test sets, but it is not currently exposed as a CLI flag.
