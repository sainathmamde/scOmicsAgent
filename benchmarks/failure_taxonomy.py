"""Count failure classes across all saved runs, by round and setup (no LLM calls).

Usage:
  python benchmarks/failure_taxonomy.py --case data/liver2026_case.json --case pbmc3k
Writes benchmarks/results/failure_taxonomy.csv (per run) and failure_taxonomy.md (summary table).
Rounds come from result folder names: <case> = r1, <case>_r2 = r2, ...
"""
import argparse
import glob
from pathlib import Path

import pandas as pd

from scomicsagent import EvalCase
from scomicsagent.evaluate import load_truth
from scomicsagent.failures import TAXONOMY, classify, load_run, round_of

PBMC3K = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad", "", labels_csv="data/pbmc3k_labels.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--results", default="benchmarks/results")
    a = ap.parse_args()

    rows = []
    for c in a.case:
        case = PBMC3K if c == "pbmc3k" else EvalCase.from_json(c)
        truth = None
        if case.labels_csv and Path(case.labels_csv).exists():
            truth = load_truth(case, None)
        for d in sorted(glob.glob(f"{a.results}/{case.name}*/*/rep*/{case.name}")):
            d = Path(d)
            run = load_run(d, case.label_vocab, truth)
            found = classify(run)
            rows.append({"case": case.name, "round": round_of(d, case.name), "setup": d.parent.parent.name,
                         "rep": d.parent.name, "accuracy": run.scores.get("label_accuracy"),
                         **{k: (v is not None and not str(v).startswith("detector error")) for k, v in found.items()},
                         **{f"{k}__evidence": v for k, v in found.items() if v}})
    if not rows:
        raise SystemExit("No runs found.")
    df = pd.DataFrame(rows)
    keys = [fc.key for fc in TAXONOMY]
    out = Path(a.results)
    df.to_csv(out / "failure_taxonomy.csv", index=False)

    groups = df.groupby(["case", "round"])
    lines = ["| Failure class | " + " | ".join(f"{c} {r} (n={len(g)})" for (c, r), g in groups) + " | Fix |",
             "|---|" + "---|" * len(groups) + "---|"]
    for fc in TAXONOMY:
        cells = []
        for _, g in groups:
            n = int(g[fc.key].sum())
            cells.append(f"{n}/{len(g)}" if n else "–")
        lines.append(f"| **{fc.key}**: {fc.description} | " + " | ".join(cells) + f" | {fc.fix} |")
    md = "\n".join(lines) + "\n"
    (out / "failure_taxonomy.md").write_text(md)
    print(md)
    print("Mean accuracy with vs without each failure (all runs):")
    for k in keys:
        if df[k].any() and (~df[k]).any():
            print(f"  {k:22s} with {df.loc[df[k], 'accuracy'].mean():.3f} (n={int(df[k].sum())})  "
                  f"without {df.loc[~df[k], 'accuracy'].mean():.3f}")
    print(f"\nPer-run details (with evidence): {out / 'failure_taxonomy.csv'}")


if __name__ == "__main__":
    main()
