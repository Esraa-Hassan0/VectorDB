"""tune_graph.py -- sweep the beam width, audit the counters, pick the best 7 knobs.

Usage (run from the repository root, with the 20M database present):

    python tune_graph.py OpenSubtitles_en_20M_emb_64.dat test_1234_500_emb_64.dat
    python tune_graph.py DB TEST --knobs 20,40,80,160,320,640,1280 --queries 200

For every knob it runs retrieve_one() on each test query and reports
  * recall@10 against exact ground truth (cached as gt_cache_<test file>.npy,
    the same cache file eval_test_set.py uses),
  * average cost per query = bytes_read + 100 * dist_bytes / 256,
  * a byte audit: bytes_read returned by the code vs bytes actually requested
    from the OS through vec_index/storage.py (they must be equal),
  * average and maximum latency (the limit is 3 s per query).
Afterwards it searches all 7-subsets of the swept knobs and prints the subset
with the lowest official score (average of 10*log10(cost) over the 7 recall
targets, brute-force penalty for targets that are not reached).
"""

from __future__ import annotations

import argparse
import itertools
import multiprocessing as mp
import os
import resource
import sys
import time

import numpy as np

from eval_test_set import _exact_worker, _normalize_l2
from vec_db import VecDB
from vec_index import start_tracking, stop_tracking

DIM = 64
TARGETS = (0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99)
PENALTY = 7.12e9
DEFAULT_KNOBS = "15,20,30,40,60,80,100,140,200,300,450,700,1000,1500,2200"
LATENCY_LIMIT_S = 2.8   # flag anything close to the 3 s hard limit


def official_score(runs):
    """runs: list of (knob, recall, cost). Returns (score, per-target picks)."""
    vs, picks = [], []
    for t in TARGETS:
        ok = [r for r in runs if r[1] >= t]
        if ok:
            best = min(ok, key=lambda r: r[2])
            vs.append(10.0 * np.log10(best[2]))
            picks.append(best[0])
        else:
            vs.append(10.0 * np.log10(PENALTY))
            picks.append(None)
    return float(np.mean(vs)), picks


def ground_truth(db_path, test_path, queries):
    cache = f"gt_cache_{os.path.basename(test_path)}.npy"
    if os.path.exists(cache):
        gt = np.load(cache)
        if len(gt) >= len(queries):
            return gt
    print("computing exact ground truth in a separate process (one pass over the DB)...")
    p = mp.Process(target=_exact_worker, args=(db_path, _normalize_l2(queries.copy()), cache))
    p.start()
    p.join()
    return np.load(cache)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("test")
    ap.add_argument("--knobs", default=DEFAULT_KNOBS)
    ap.add_argument("--queries", type=int, default=0, help="use only the first N queries")
    args = ap.parse_args()

    n_test = os.path.getsize(args.test) // (DIM * 4)
    Q = np.array(np.memmap(args.test, dtype=np.float32, mode="r", shape=(n_test, DIM)))
    gt = ground_truth(args.db, args.test, Q)
    if args.queries:
        Q, gt = Q[: args.queries], gt[: args.queries]
    knobs = [int(x) for x in args.knobs.split(",")]

    if not VecDB.index_exists(args.db):
        raise SystemExit("index files not found in generated_index/ -- build first")
    db = VecDB(database_file_path=args.db, new_db=False)

    print(f"{len(Q)} queries, knobs={knobs}\n")
    print(f"{'knob':>6} {'recall':>8} {'cost/q':>12} {'v':>7} {'avg ms':>8} {'max ms':>8} "
          f"{'bytes/q':>10} {'dist/q':>10}  audit")
    runs, invalid = [], set()
    for k in knobs:
        tot_b = tot_d = 0
        hits = 0.0
        lat = []
        start_tracking()
        for i in range(len(Q)):
            t0 = time.perf_counter()
            res, b, d = db.retrieve_one(Q[i], k, 10)
            lat.append(time.perf_counter() - t0)
            tot_b += b
            tot_d += d
            hits += len(set(res) & set(gt[i].tolist())) / 10.0
        os_bytes = stop_tracking()
        recall = hits / len(Q)
        cost = (tot_b + 100.0 * tot_d / 256.0) / len(Q)
        audit = "PASS" if os_bytes == tot_b else f"FAIL(os={os_bytes}, reported={tot_b})"
        too_slow = max(lat) > LATENCY_LIMIT_S
        if too_slow:
            invalid.add(k)
        print(f"{k:>6} {recall:>8.4f} {cost:>12,.0f} {10*np.log10(cost):>7.2f} "
              f"{1000*np.mean(lat):>8.1f} {1000*max(lat):>8.1f} "
              f"{tot_b/len(Q):>10,.0f} {tot_d/len(Q):>10,.0f}  {audit}"
              f"{'  SLOW' if too_slow else ''}", flush=True)
        if not too_slow:
            runs.append((k, recall, cost))

    print(f"\npeak RSS of this process: {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024:.0f} MB "
          "(includes the test harness; the limit applies to retrieval)")
    if invalid:
        print(f"knobs excluded because a query took > {LATENCY_LIMIT_S}s: {sorted(invalid)}")
    if len(runs) < 7:
        print("fewer than 7 usable knobs; using all of them")
        subsets = [tuple(runs)]
    else:
        subsets = itertools.combinations(runs, 7)
    best = None
    for sub in subsets:
        sc, picks = official_score(list(sub))
        if best is None or sc < best[0]:
            best = (sc, sub, picks)
    sc, sub, picks = best
    print(f"\nbest 7-knob ladder on this test set: {[r[0] for r in sub]}")
    print(f"estimated score (lower is better): {sc:.3f}")
    for t, p in zip(TARGETS, picks):
        print(f"  target {t:.2f}: " + ("NOT REACHED (penalty)" if p is None else f"knob {p}"))
    print("\nTip: run this on a SECOND test set and keep knobs that reach each target on both with a "
          "margin (the final queries are different from yours).")


if __name__ == "__main__":
    main()
