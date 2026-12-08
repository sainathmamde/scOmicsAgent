"""Would reward-guided selection have helped? Offline best-of-k on runs you already have (free).

Reads benchmarks/results/reward_study.csv (run benchmarks/reward_study.py first). For each case,
round and setup with several runs, and each k: average over every k-subset of runs the accuracy of
the highest-reward run (selected), the subset mean (random = expected single run) and the best
(oracle).

Usage: python benchmarks/best_of_n.py [--csv benchmarks/results/reward_study.csv]
"""
import argparse
from pathlib import Path

import pandas as pd

from scomicsagent.selection import offline_best_of_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="benchmarks/results/reward_study.csv")
    a = ap.parse_args()
    df = pd.read_csv(a.csv)
    parts = df["run"].str.split("/", expand=True)        # e.g. liver2026_r3 / opus / rep1
    df["group"] = parts[0]
    df["setup"] = parts[1]
    res = offline_best_of_n(df, group_cols=("group", "setup"))
    res = res[res.n_runs >= 2]
    if res.empty:
        raise SystemExit("Need at least 2 runs per setup.")
    out = Path(a.csv).with_name("best_of_n.md")
    lines = ["| Case / round | Setup | k | Runs | Selected by reward | Random (1 run) | Oracle | Gain | Share of oracle gain |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in res.itertuples():
        lines.append(f"| {r.group} | {r.setup} | {r.k} | {r.n_runs} | {r.selected:.3f} | {r.random:.3f} | "
                     f"{r.oracle:.3f} | {r.gain_vs_random:+.3f} | {r.share_of_oracle_gain if r.share_of_oracle_gain is not None else '–'} |")
    top = res.loc[res.groupby(["group", "setup"]).k.idxmax()]
    lines += ["", f"At the largest k per setup: mean gain {top.gain_vs_random.mean():+.3f} accuracy over a single run; "
                  f"reward selection captured {top.share_of_oracle_gain.dropna().mean():.0%} of the oracle's gain on average."]
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
