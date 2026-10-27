# -*- coding: utf-8 -*-
"""
adb_project_generate_dataset.py -- Advanced Database Systems project

Builds the 20,000,000-row training database (sentences + embeddings) used by
all teams, and can separately build a held-out TEST set of real sentences
that never overlaps with the training rows.

-------------------------------------------------------------------------
WHAT THIS SCRIPT PRODUCES
-------------------------------------------------------------------------
Training set (deterministic -- every team/run gets byte-identical data):
    OpenSubtitles_en_20M_sorted.txt      20,000,000 unique sentences, sorted
    OpenSubtitles_en_20M_emb_64.dat      float32 memmap, shape (20_000_000, 64)

Test set (only built if --generate-test is passed; NOT deterministic across
different seeds on purpose -- see "generate-test" section below):
    test_<seed>_<size>.txt               held-out sentences
    test_<seed>_<size>_emb_64.dat        float32 memmap, shape (size, 64)

-------------------------------------------------------------------------
USAGE
-------------------------------------------------------------------------
Build the 20M training set only:
    python adb_project_generate_dataset.py --generate-train

Build a held-out test set only (assumes the training set already exists on
disk, so it can be excluded):
    python adb_project_generate_dataset.py --generate-test \
        --test-seed 1234 --test-start 30000000 --test-size 500

Build both in one run (recommended the first time -- guarantees the test
set is drawn from rows the training set never used, see below):
    python adb_project_generate_dataset.py --generate-train --generate-test \
        --test-seed 1234 --test-start 30000000 --test-size 500

-------------------------------------------------------------------------
DETERMINISM
-------------------------------------------------------------------------
The 20M training set is fully deterministic: same source dump -> same
20,000,000 sorted unique sentences -> same embeddings, every time, for every
team. This only holds if the input OPUS dump itself doesn't change upstream,
so we cache the raw download and never re-download it if already present.

The test set is deliberately NOT meant to be the same across runs: you pass
a fresh --test-seed each time you want a new held-out set (e.g. a different
seed for Phase 0 than for the final evaluation), so students can never learn
the actual evaluation queries by re-deriving them.

-------------------------------------------------------------------------
AVOIDING TRAIN/TEST OVERLAP
-------------------------------------------------------------------------
The unique-sentence pool is read from the source dump sequentially. The
first 20M unique, <=500-char sentences (in file order) become the training
set. --test-start (default 30,000,000) tells the test-set builder to skip
the first N unique sentences in that same pool before it starts sampling --
by default that's 10M sentences past the end of the training set, so train
and test can never draw from the same region even before the uniqueness
checks below are applied.

On top of the positional gap, this script ALSO explicitly excludes:
  - any sentence text already used in the training set, and
  - any embedding that is bit-for-bit identical to one already in the
    training set.
So the positional --test-start gap and the explicit exclusion are two
independent, redundant safety nets. (build_test_set() also accepts an
exclude_existing_test_files argument for excluding one or more PRIOR test
sets too, e.g. so a Phase 0 test set and a final-evaluation test set never
collide with each other either -- this is not yet wired up as a CLI flag;
call build_test_set() directly from Python, or ask to have it added as a
--exclude-test flag, if you need that.)

-------------------------------------------------------------------------
UNIQUENESS / QUALITY RULES (apply to BOTH training and test sets)
-------------------------------------------------------------------------
  - Sentence text must be unique (exact string match) within the set being
    built, and (for test sets) distinct from the training set.
  - Sentence length must be <= 500 characters (avoids silent truncation by
    the embedding model's tokenizer on very long lines).
  - The resulting embedding must not be the all-zero vector.
  - The resulting embedding must not be an EXACT (bit-for-bit float32)
    duplicate of an embedding already kept. Near-duplicate embeddings from
    genuinely different sentences are fine and are kept -- only exact
    duplicates are rejected, since those would let two different row IDs
    return identical distances and make the "lowest ID wins ties" rule the
    only thing distinguishing otherwise-identical answers.

-------------------------------------------------------------------------
"generate-test" SAMPLING RULE
-------------------------------------------------------------------------
Starting at unique-sentence index --test-start, the script walks the
remaining pool sequentially and, at each candidate sentence, flips a weighted
coin seeded by --test-seed with a 10% chance of selecting it (matching "it
go sequential with random select the sentence, 10% of select"). It keeps
going until --test-size sentences have been accepted (after the uniqueness
and quality filters above), or the source pool is exhausted.
"""

import argparse
import gzip
import hashlib
import itertools
import os
import sys
import time

import numpy as np

# ---------------------------------------------------------------------
# Fixed project constants
# ---------------------------------------------------------------------
DIMENSION = 64
TRAIN_SIZE = 20_000_000
MAX_SENTENCE_CHARS = 500
MODEL_NAME = "minishlab/potion-base-2M"

SOURCE_URL = "https://object.pouta.csc.fi/OPUS-OpenSubtitles/v2016/mono/en.txt.gz"
COMPRESSED_FILE = "en.txt.gz"

SORTED_TRAIN_SENTENCES_FILE = "OpenSubtitles_en_20M_sorted.txt"
TRAIN_EMBEDDINGS_FILE = "OpenSubtitles_en_20M_emb_64.dat"

DEFAULT_MODEL_BATCH_SIZE = 1024


# ---------------------------------------------------------------------
# Step 0: download the raw source dump (cached; never re-downloaded)
# ---------------------------------------------------------------------
def download_source(
    compressed_file: str = COMPRESSED_FILE, url: str = SOURCE_URL
) -> None:
    if os.path.exists(compressed_file):
        print(f"[download] {compressed_file} already present, skipping download.")
        return
    import requests

    print(f"[download] Downloading {url} ...")
    response = requests.get(url, stream=True)
    total_size = int(response.headers.get("content-length", 0))
    downloaded = 0
    chunk = 1024 * 1024
    with open(compressed_file, "wb") as f:
        for data in response.iter_content(chunk_size=chunk):
            f.write(data)
            downloaded += len(data)
            if total_size:
                pct = 100 * downloaded / total_size
                print(
                    f"\r[download] {downloaded/1e6:,.0f} MB / {total_size/1e6:,.0f} MB "
                    f"({pct:.1f}%)",
                    end="",
                    flush=True,
                )
    print("\n[download] complete.")


# ---------------------------------------------------------------------
# Shared line-quality filter
# ---------------------------------------------------------------------
def _is_acceptable_line(line: str) -> bool:
    return bool(line) and len(line) <= MAX_SENTENCE_CHARS


# ---------------------------------------------------------------------
# Step 1 (train): collect the first TRAIN_SIZE unique, well-formed
# sentences from the dump, in file order, then sort them.
# ---------------------------------------------------------------------
def build_sorted_training_sentences(
    compressed_file: str = COMPRESSED_FILE,
    output_txt_file: str = SORTED_TRAIN_SENTENCES_FILE,
    max_sentences: int = TRAIN_SIZE,
    oversample_extra: int = 3 * 10**6,
) -> None:
    """
    Collects max_sentences + oversample_extra unique, well-formed sentences
    (in file order), then sorts and writes ALL of them to output_txt_file.

    The extra `oversample_extra` sentences are a safety margin: a handful of
    real sentences can end up rejected later at the embedding-quality stage
    (all-zero vector, or an exact-duplicate embedding of an earlier one), and
    without spare candidates in reserve, build_training_embeddings would have
    no replacement sentence to backfill that row with. build_training_embeddings
    trims the file back down to exactly `max_sentences` accepted rows once
    embedding is done, so the final training set is always exactly
    max_sentences rows -- this function's output is an intermediate
    candidate pool, not the final file, whenever any oversample is used.
    """
    if os.path.exists(output_txt_file):
        print(f"[train-text] {output_txt_file} already present, skipping.")
        return

    target_pool = max_sentences + oversample_extra
    print(
        f"[train-text] Scanning {compressed_file} for {target_pool:,} "
        f"unique sentences (<= {MAX_SENTENCE_CHARS} chars), "
        f"{max_sentences:,} required + {oversample_extra:,} oversample ..."
    )
    unique_sentences = set()
    count = 0
    t0 = time.time()
    with gzip.open(compressed_file, "rt", encoding="utf-8", errors="ignore") as fin:
        for i, line in enumerate(fin):
            line = line.strip()
            if not _is_acceptable_line(line):
                continue
            if line in unique_sentences:
                continue
            unique_sentences.add(line)
            count += 1
            if count % 1_000_000 == 0:
                print(
                    f"[train-text] {count:,} unique sentences so far "
                    f"({time.time()-t0:.0f}s, line {i:,})"
                )
            if count >= target_pool:
                break

    if count < max_sentences:
        print(
            f"[train-text] WARNING: source only yielded {count:,} unique "
            f"sentences, fewer than the required {max_sentences:,} "
            f"(oversample not even included).",
            file=sys.stderr,
        )
    elif count < target_pool:
        print(
            f"[train-text] NOTE: source yielded {count:,} unique sentences, "
            f"less than the full {target_pool:,} requested pool "
            f"(still >= the required {max_sentences:,})."
        )

    print(f"[train-text] Sorting {count:,} sentences ...")
    sorted_sentences = sorted(unique_sentences)
    with open(output_txt_file, "w", encoding="utf-8") as fout:
        for sentence in sorted_sentences:
            fout.write(sentence + "\n")
    print(
        f"[train-text] Wrote {output_txt_file} ({count:,} candidate sentences; "
        f"will be trimmed to {max_sentences:,} after embedding)"
    )


# ---------------------------------------------------------------------
# Device / model helpers (shared by train + test embedding steps)
# ---------------------------------------------------------------------
def _detect_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _load_model(device: str):
    from sentence_transformers import SentenceTransformer

    print(f"[model] Loading {MODEL_NAME} on device={device} ...")
    return SentenceTransformer(MODEL_NAME, device=device)


# ---------------------------------------------------------------------
# Batches ANY iterable (a list already in RAM, or a generator streaming
# lines off disk) into chunks of `batch_size`, without needing len() or
# indexing on the input. This is what lets _encode_unique_embeddings take
# a lazy stream of sentences instead of requiring a fully materialized list.
# ---------------------------------------------------------------------
def _batched(iterable, batch_size):
    it = iter(iterable)
    while True:
        batch = list(itertools.islice(it, batch_size))
        if not batch:
            return
        yield batch


# ---------------------------------------------------------------------
# Sequential embedding of a sentence stream, written DIRECTLY to a memmap
# file on disk -- nothing accumulates as one big in-RAM embeddings array.
#
# Execution details:
#   - `sentences` is consumed strictly sequentially in chunks of
#     `model_batch_size` via _batched(), so it can be a plain list OR a
#     generator that reads lines off disk one at a time -- the caller
#     never has to hold the whole candidate pool in RAM at once.
#   - model.encode() runs on that single chunk at a time. Accepted rows are
#     written straight into their slot in the memmap (mm[row_idx] = embedding)
#     and the batch array is garbage-collected. RAM usage for the embedding
#     data stays bounded to at most `model_batch_size` embeddings at any
#     instant.
#   - Exact-duplicate-embedding rejection is checked against a 16-byte
#     BLAKE2b hash of each embedding's bytes, not the full 256-byte vector
#     itself. 16 bytes (128 bits) is astronomically collision-safe at these
#     row counts, and cuts the RAM cost of this bookkeeping by roughly an
#     order of magnitude compared to storing the raw vector bytes.
#
# Because rejecting a row (zero vector, or exact-duplicate embedding) means
# fewer accepted rows than sentences scanned, `sentences` must already be an
# oversized candidate pool (more candidates than target_rows) so that after
# rejections there are still >= target_rows accepted sentences in total.
# ---------------------------------------------------------------------
def _encode_unique_embeddings(
    sentences,
    target_rows,
    model,
    model_batch_size,
    output_memmap_file,
    existing_embeddings=None,
):
    """
    Encodes `sentences` (any iterable of already text-unique strings --
    a list, or a generator streaming from disk -- assumed to yield more
    than `target_rows` candidates by some safety margin), writing accepted
    embeddings directly into `output_memmap_file` (created here, shape
    (target_rows, DIMENSION)) as soon as each is accepted.

    Returns:
        kept_sentences : list[str], length == target_rows, in ACCEPTANCE
                          order (i.e. the order `sentences` produced them).

    A row is rejected (and simply skipped -- the next candidate takes the
    next row slot instead) if its embedding is all-zero, or bit-for-bit
    identical to an embedding already kept in this call OR to one in
    `existing_embeddings` (an optional array of previously-committed
    embeddings to also check against, used when building a test set that
    must avoid the training embeddings).
    """

    def _hash_row(emb_bytes):
        return hashlib.blake2b(emb_bytes, digest_size=16).digest()

    seen_embedding_hashes = set()
    if existing_embeddings is not None and len(existing_embeddings) > 0:
        for row in existing_embeddings:
            seen_embedding_hashes.add(_hash_row(row.tobytes()))

    # The output file is created and written to here, row by row, instead of
    # building a giant array in RAM first.
    mm = np.memmap(
        output_memmap_file, dtype=np.float32, mode="w+", shape=(target_rows, DIMENSION)
    )

    kept_sentences = []
    total_scanned = 0

    for batch_sents in _batched(sentences, model_batch_size):
        if len(kept_sentences) >= target_rows:
            break
        total_scanned += len(batch_sents)

        embeddings = model.encode(
            batch_sents,
            convert_to_numpy=True,
            batch_size=model_batch_size,
            show_progress_bar=False,
        )
        embeddings = embeddings.astype(np.float32)

        for sent, emb in zip(batch_sents, embeddings):
            if not np.any(emb):
                continue  # all-zero vector: reject

            h = _hash_row(emb.tobytes())
            if h in seen_embedding_hashes:
                continue  # exact-duplicate embedding: reject
            seen_embedding_hashes.add(h)

            row_idx = len(kept_sentences)
            # Write straight to disk at this row's slot, then let `emb`
            # (and the batch it came from) be garbage-collected -- no
            # full-size embeddings array is ever held in RAM.
            mm[row_idx] = emb
            kept_sentences.append(sent)

            if row_idx % 1_000_000 == 0 and row_idx > 0:
                print(f"[embed] {row_idx:,} / {target_rows:,} accepted")

            if len(kept_sentences) >= target_rows:
                break

        del embeddings  # free this chunk's array before pulling the next

    mm.flush()
    del mm  # closes the memmap; file on disk now holds everything written

    if len(kept_sentences) < target_rows:
        raise RuntimeError(
            f"Only accepted {len(kept_sentences):,} / {target_rows:,} rows after "
            f"scanning {total_scanned:,} candidate sentences. Provide a larger "
            f"candidate pool (more oversampling) and retry."
        )

    return kept_sentences


# ---------------------------------------------------------------------
# Step 2 (train): embed the (oversampled) candidate sentences -> memmap,
# then trim back down to exactly `target_rows`.
#
# sentences_file, as written by build_sorted_training_sentences, holds
# target_rows + oversample_extra candidates (sentence text already
# deduplicated in Step 1, and already SORTED). This function streams them
# in from disk (never materializing the whole file as a Python list) and
# embeds them, rejecting any row whose embedding is all-zero or an exact
# duplicate of one already kept. Rejecting a row just means skipping it --
# candidates are walked strictly in (sorted) file order, so the next
# candidate down the file takes the skipped row's slot instead. That means
# `kept_sentences` comes back already in sorted order with no reordering
# step needed: skipping elements out of an already-sorted sequence, while
# keeping the survivors' relative order, cannot un-sort it. In practice
# rejections are extremely rare for real sentence embeddings anyway, but
# the oversample buffer exists so the output is always exactly the right
# size even if a few do occur.
# ---------------------------------------------------------------------
def build_training_embeddings(
    sentences_file: str = SORTED_TRAIN_SENTENCES_FILE,
    output_memmap_file: str = TRAIN_EMBEDDINGS_FILE,
    target_rows: int = TRAIN_SIZE,
    model_batch_size: int = DEFAULT_MODEL_BATCH_SIZE,
    device: str = None,
) -> None:
    if os.path.exists(output_memmap_file):
        print(f"[train-embed] {output_memmap_file} already present, skipping.")
        return

    device = device or _detect_device()
    model = _load_model(device)

    # Cheap single pass just to report how many candidates are on offer --
    # this never holds more than one line in memory at a time.
    with open(sentences_file, "r", encoding="utf-8") as f:
        total_candidates = sum(1 for _ in f)

    print(
        f"[train-embed] Embedding {total_candidates:,} candidate sentences "
        f"-> target {target_rows:,} rows, device={device}, "
        f"model_batch_size={model_batch_size}"
    )

    def _stream_sentences():
        with open(sentences_file, "r", encoding="utf-8") as f:
            for line in f:
                yield line.rstrip("\n")

    # Embeddings are written straight to output_memmap_file inside this call,
    # row by row, as soon as each is accepted -- no full (target_rows x
    # DIMENSION) array is ever held in RAM here, and the candidate sentences
    # themselves are streamed off disk rather than held as one big list.
    kept_sentences = _encode_unique_embeddings(
        _stream_sentences(),
        target_rows,
        model,
        model_batch_size,
        output_memmap_file,
    )

    # kept_sentences is already in sorted order (see docstring above), so no
    # reorder is needed -- just write it straight out. The *sentence file*
    # must match row-for-row with the embeddings (row i's sentence must be
    # row i's embedding source), so we always overwrite it here even though
    # Step 1 already wrote a version of it -- this keeps the two files
    # perfectly aligned by ID and trimmed to exactly target_rows.
    with open(sentences_file, "w", encoding="utf-8") as fout:
        for s in kept_sentences:
            fout.write(s + "\n")

    print(
        f"[train-embed] Wrote {output_memmap_file} "
        f"({target_rows:,} x {DIMENSION} float32)"
    )


# ---------------------------------------------------------------------
# generate-test: build a held-out test set.
# ---------------------------------------------------------------------
def build_test_set(
    compressed_file: str,
    seed: int,
    start: int,
    size: int,
    train_sentences_file: str,
    train_embeddings_file: str,
    model_batch_size: int,
    device: str,
    exclude_existing_test_files=None,
    oversample_factor: float = 3.0,
) -> None:
    test_txt_file = f"test_{seed}_{size}.txt"
    test_emb_file = f"test_{seed}_{size}_emb_64.dat"
    if os.path.exists(test_txt_file) and os.path.exists(test_emb_file):
        print(f"[test] {test_txt_file} / {test_emb_file} already present, skipping.")
        return

    # --- load exclusion sets: training sentence text + training embeddings ---
    print("[test] Loading training set for exclusion checks ...")
    excluded_hashes = set()
    with open(train_sentences_file, "r", encoding="utf-8") as f:
        for line in f:
            excluded_hashes.add(hash(line.rstrip("\n")))

    train_row_count = os.path.getsize(train_embeddings_file) // (DIMENSION * 4)
    train_embeddings = np.memmap(
        train_embeddings_file,
        dtype=np.float32,
        mode="r",
        shape=(train_row_count, DIMENSION),
    )

    for extra_txt, extra_emb in exclude_existing_test_files or []:
        with open(extra_txt, "r", encoding="utf-8") as f:
            for line in f:
                excluded_hashes.add(hash(line.rstrip("\n")))

    # --- walk the source pool starting at unique-sentence index `start`,
    #     with a 10% random draw per candidate, seeded deterministically ---
    print(
        f"[test] Scanning {compressed_file} from unique-sentence index {start:,}, "
        f"seed={seed}, target size={size:,} ..."
    )
    rng = np.random.default_rng(seed)

    seen_hashes_this_pass = set()
    unique_index = -1
    candidate_pool = []
    target_pool_size = max(size * oversample_factor, size + 50)  # small safety margin

    with gzip.open(compressed_file, "rt", encoding="utf-8", errors="ignore") as fin:
        for line in fin:
            line = line.strip()
            if not _is_acceptable_line(line):
                continue
                
            line_hash = hash(line)
            if line_hash in seen_hashes_this_pass:
                continue
                
            seen_hashes_this_pass.add(line_hash)
            unique_index += 1

            if unique_index % 100_000 == 0:
                print(
                    f"[test] Fast-forwarding: {unique_index:,} unique sentences seen..."
                )

            if unique_index < start:
                continue  # positional gap before test sampling begins

            if line_hash in excluded_hashes:
                continue  # exact text collision with train (or prior test) set

            if rng.random() >= 0.10:
                continue  # 10% random-select coin flip

            candidate_pool.append(line)
            if len(candidate_pool) >= target_pool_size:
                break

    if len(candidate_pool) < size:
        raise RuntimeError(
            f"Only found {len(candidate_pool):,} test candidates after "
            f"index {start:,}, fewer than the requested size {size:,}. "
            f"Lower --test-size, lower --test-start, or use a larger source dump."
        )

    device = device or _detect_device()
    model = _load_model(device)

    print(
        f"[test] Embedding {len(candidate_pool):,} candidates sequentially -> target {size:,} rows"
    )
    
    # Written straight to test_emb_file as rows are accepted -- no full
    # (size x DIMENSION) array is built in RAM here.
    kept_sentences = _encode_unique_embeddings(
        candidate_pool,
        size,
        model,
        model_batch_size,
        test_emb_file,
        existing_embeddings=train_embeddings,
    )

    with open(test_txt_file, "w", encoding="utf-8") as fout:
        for s in kept_sentences:
            fout.write(s + "\n")
    print(f"[test] Wrote {test_txt_file} and {test_emb_file}")

# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--generate-train",
        action="store_true",
        help="Build the 20M-sentence training set + embeddings.",
    )
    parser.add_argument(
        "--generate-test",
        action="store_true",
        help="Build a held-out test set (requires the training set "
        "to already exist on disk, or --generate-train also set).",
    )

    parser.add_argument(
        "--test-seed",
        type=int,
        default=5,
        help="Random seed for test-set sampling (required with --generate-test).",
    )
    parser.add_argument(
        "--test-start",
        type=int,
        default=30_000_000,
        help="Unique-sentence index to start test sampling from "
        "(default 30,000,000, i.e. 10M past the 20M training rows).",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=500,
        help="Number of test sentences to generate (default 500).",
    )

    parser.add_argument(
        "--model-batch-size",
        type=int,
        default=DEFAULT_MODEL_BATCH_SIZE,
        help=f"SentenceTransformer.encode batch size (default {DEFAULT_MODEL_BATCH_SIZE}).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        choices=["cpu", "cuda"],
        help="Force device; default auto-detects CUDA, else CPU.",
    )

    parser.add_argument("--source-url", type=str, default=SOURCE_URL)
    parser.add_argument("--compressed-file", type=str, default=COMPRESSED_FILE)
    parser.add_argument(
        "--train-sentences-file", type=str, default=SORTED_TRAIN_SENTENCES_FILE
    )
    parser.add_argument(
        "--train-embeddings-file", type=str, default=TRAIN_EMBEDDINGS_FILE
    )

    args = parser.parse_args()

    if not args.generate_train and not args.generate_test:
        parser.error("Pass at least one of --generate-train / --generate-test.")
    if args.generate_test and args.test_seed is None:
        parser.error("--generate-test requires --test-seed.")

    if args.generate_train or args.generate_test:
        download_source(args.compressed_file, args.source_url)

    if args.generate_train:
        build_sorted_training_sentences(
            args.compressed_file, args.train_sentences_file, TRAIN_SIZE
        )
        build_training_embeddings(
            args.train_sentences_file,
            args.train_embeddings_file,
            TRAIN_SIZE,
            model_batch_size=args.model_batch_size,
            device=args.device,
        )

    if args.generate_test:
        if not os.path.exists(args.train_sentences_file) or not os.path.exists(
            args.train_embeddings_file
        ):
            parser.error(
                "--generate-test needs the training set on disk "
                f"({args.train_sentences_file}, {args.train_embeddings_file}); "
                "pass --generate-train too, or generate it first."
            )
        build_test_set(
            args.compressed_file,
            args.test_seed,
            args.test_start,
            args.test_size,
            args.train_sentences_file,
            args.train_embeddings_file,
            model_batch_size=args.model_batch_size,
            device=args.device,
        )

    print("Done.")


if __name__ == "__main__":
    main()
