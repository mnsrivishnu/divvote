"""One-glance DivVote summary from cached results (no API calls, cache only).

Prints a single clean table -- baseline SHD vs DivVote mean SHD (uniform, k=5,
averaged over the 20 k-means seeds of the Section 7.2 seed-stability study) with
the % SHD reduction per benchmark -- followed by the five selected medoid
prompts. Reads results/seed_stability.csv and data/prompts/medoids.json; runs
nothing and calls no model.

Run from the repo root:
    python -m experiments.demo
"""

import csv
import json
import os

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SEED_CSV = os.path.join(REPO_ROOT, "results", "seed_stability.csv")
MEDOIDS = os.path.join(REPO_ROOT, "data", "prompts", "medoids.json")

# Print benchmarks in the base paper's size order (Table I).
ORDER = ["asia", "cancer", "medical_diagnostic", "covid19", "endorisk"]
SCHEME = "uniform"       # headline DivVote aggregation


def _load_rows():
    if not os.path.exists(SEED_CSV):
        raise SystemExit(
            f"Missing {os.path.relpath(SEED_CSV, REPO_ROOT)} -- run "
            "`python -m experiments.seed_stability` first (it populates the "
            "cache this demo reads).")
    rows = {}
    with open(SEED_CSV, newline="") as f:
        for r in csv.DictReader(f):
            if r["scheme"] == SCHEME:
                rows[r["benchmark"]] = r
    return rows


def main():
    rows = _load_rows()
    medoids = json.loads(open(MEDOIDS, encoding="utf-8").read())
    k = medoids["metadata"]["k"]

    n_seeds = next((r["n_seeds"] for r in rows.values()), "?")
    print(f"DivVote vs 7-verb baseline  (uniform, k={k}, bge-m3, reference; "
          f"DivVote SHD = mean +/- std over {n_seeds} seeds)")
    print(f"{'benchmark':<20}{'Baseline':>9}{'DivVote (mean+/-std)':>22}"
          f"{'reduction':>11}{'beats base':>12}")
    print("-" * 74)
    tot_base = tot_dv = 0.0
    for name in ORDER:
        r = rows.get(name)
        if r is None:
            continue
        base = float(r["baseline_SHD"])
        mean = float(r["mean_SHD"])
        std = float(r["std_SHD"])
        red = (base - mean) / base * 100 if base else 0.0
        beat = f"{r['n_beat_base']}/{r['n_seeds']}"
        tot_base += base
        tot_dv += mean
        print(f"{name:<20}{base:>9.0f}{mean:>13.2f} +/-{std:>5.2f}"
              f"{red:>10.1f}%{beat:>12}")
    print("-" * 74)
    tot_red = (tot_base - tot_dv) / tot_base * 100 if tot_base else 0.0
    print(f"{'TOTAL':<20}{tot_base:>9.0f}{tot_dv:>13.2f}{'':>8}"
          f"{tot_red:>10.1f}%{'':>12}")

    print(f"\nThe {k} DivVote medoid prompts (clustered from the "
          f"{medoids['metadata']['pool_size']}-prompt pool):")
    for i, m in enumerate(medoids["medoids"], 1):
        print(f"  {i}. {m}")


if __name__ == "__main__":
    main()
