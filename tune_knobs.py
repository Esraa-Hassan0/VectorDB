"""Pick the 7 knob values for the evaluator from a sweep of (knob, recall, cost_per_query).

usage: python tune_knobs.py sweep.csv     # columns: knob,recall,cost
Score = mean(10*log10(cost of cheapest run with recall >= T)), penalty 7.12e9 if none."""

import csv, sys, math

TARGETS = [0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
PEN = 7.12e9
rows = [
    (int(r["knob"]), float(r["recall"]), float(r["cost"]))
    for r in csv.DictReader(open(sys.argv[1]))
]
chosen = {}
for t in TARGETS:
    ok = [r for r in rows if r[1] >= t]
    if ok:
        k, rec, c = min(ok, key=lambda r: r[2])
        chosen[t] = (k, rec, c)
knobs = sorted({v[0] for v in chosen.values()})
print(
    "knob values to submit:", knobs, "(add spare values near the hardest target if < 7)"
)
tot = 0
for t in TARGETS:
    c = chosen[t][2] if t in chosen else PEN
    tot += 10 * math.log10(c)
    print(
        f"target {t:.2f}: "
        + (
            f"knob={chosen[t][0]} recall={chosen[t][1]:.4f} cost={c:,.0f}"
            if t in chosen
            else "NOT REACHED"
        )
    )
print(f"score = {tot / len(TARGETS):.3f}")
