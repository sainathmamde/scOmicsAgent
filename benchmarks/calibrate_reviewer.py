"""Calibrate the reviewer's approval rule against runs with known accuracy (no LLM calls).

For every saved run it recomputes the evidence-based quality scorecard offline from the run's
processed.h5ad, then compares it with the run's actual accuracy against published labels:
  - how well each scorecard metric tracks accuracy (Spearman correlation)
  - for a sweep of marker-support thresholds, how cleanly "approve" separates good runs from bad
  - how the old LLM-judgment verdicts compared
A run counts as good if its accuracy is within --margin of that case's baseline.

Usage:
  python benchmarks/calibrate_reviewer.py --case data/liver2026_case.json --baseline 0.804
  python benchmarks/calibrate_reviewer.py --case pbmc3k --baseline 0.938
  python benchmarks/calibrate_reviewer.py --case data/liver2026_case.json --baseline 0.804 --case pbmc3k --baseline 0.938
"""
import argparse
import glob
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scomicsagent import EvalCase
from scomicsagent.tools import QUALITY_THRESHOLDS, quality_scorecard

PBMC3K = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad", "", labels_csv="data/pbmc3k_labels.csv")


def last_panel(run_dir: Path, adata) -> dict | None:
    if "annotate_panel" in adata.uns:
        return json.loads(adata.uns["annotate_panel"])
    tr = run_dir / "trace.jsonl"
    if not tr.exists():
        return None
    panel = None
    for line in tr.read_text().splitlines():
        ev = json.loads(line)
        if ev.get("kind") == "tool_call" and ev.get("name") == "annotate" and ev["input"].get("marker_json"):
            try:
                panel = json.loads(ev["input"]["marker_json"])
            except json.JSONDecodeError:
                pass
    return panel


def collect(case: EvalCase, baseline: float, margin: float) -> pd.DataFrame:
    n_loaded = ad.read_h5ad(case.data_path, backed="r").n_obs
    rows = []
    for d in sorted(glob.glob(f"benchmarks/results/{case.name}*/*/rep*/{case.name}")):
        d = Path(d)
        if not (d / "processed.h5ad").exists() or not (d / "scores.json").exists():
            continue
        s = json.loads((d / "scores.json").read_text())
        a = ad.read_h5ad(d / "processed.h5ad")
        panel = last_panel(d, a)
        card = quality_scorecard(a, panel, case.label_vocab or None, a.n_obs / n_loaded)
        reviews = json.loads((d / "reviews.json").read_text()) if (d / "reviews.json").exists() else []
        old = reviews[-1].get("verdict") if reviews else None
        m = card["metrics"]
        acc = s.get("label_accuracy")
        rows.append({"case": case.name, "run": str(d.parent.parent.parent.name) + "/" + d.parent.parent.name + "/" + d.parent.name,
                     "accuracy": acc, "macro_f1": s.get("macro_f1"),
                     "good": acc is not None and acc >= baseline - margin,
                     "old_verdict": old, "new_verdict": card["recommended_verdict"],
                     "marker_supported_frac": m.get("marker_supported_frac", 0.0),
                     "unresolved_frac": m.get("unresolved_frac", 1.0),
                     "n_clusters": m.get("n_clusters"),
                     "blocking": " | ".join(card["blocking"])[:160]})
    return pd.DataFrame(rows)


def separation(df: pd.DataFrame, approve: pd.Series) -> dict:
    good = df["good"]
    tp = int((approve & good).sum()); fp = int((approve & ~good).sum())
    fn = int((~approve & good).sum()); tn = int((~approve & ~good).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return {"approved": int(approve.sum()), "good_approved": tp, "bad_approved": fp,
            "good_rejected": fn, "bad_rejected": tn, "balanced_acc": round((sens + spec) / 2, 3),
            "mean_acc_approved": round(float(df.loc[approve, "accuracy"].mean()), 3) if approve.any() else None,
            "mean_acc_rejected": round(float(df.loc[~approve, "accuracy"].mean()), 3) if (~approve).any() else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--baseline", action="append", type=float, required=True)
    ap.add_argument("--margin", type=float, default=0.02, help="good = accuracy >= baseline - margin")
    a = ap.parse_args()
    if len(a.case) != len(a.baseline):
        raise SystemExit("Give one --baseline per --case")

    df = pd.concat([collect(PBMC3K if c == "pbmc3k" else EvalCase.from_json(c), b, a.margin)
                    for c, b in zip(a.case, a.baseline)], ignore_index=True)
    if df.empty:
        raise SystemExit("No finished runs found under benchmarks/results/")
    pd.set_option("display.width", 220)
    print(f"{len(df)} runs ({int(df.good.sum())} good, {int((~df.good).sum())} bad)\n")
    print(df[["case", "run", "accuracy", "good", "old_verdict", "new_verdict", "marker_supported_frac",
              "unresolved_frac", "n_clusters"]].to_string(index=False))

    print("\nHow well each metric tracks accuracy (Spearman):")
    for col in ["marker_supported_frac", "unresolved_frac", "n_clusters"]:
        sub = df[[col, "accuracy"]].dropna()
        if len(sub) > 2 and sub[col].nunique() > 1:
            print(f"  {col:24s} rho = {sub[col].rank().corr(sub['accuracy'].rank()):+.2f}")

    print("\nOld LLM-judgment verdicts:", separation(df, df["old_verdict"] == "approve"))
    print("New scorecard (current thresholds):", separation(df, df["new_verdict"] == "approve"))

    print("\nSweep of min_marker_supported_frac (unresolved <= "
          f"{QUALITY_THRESHOLDS['max_unresolved_frac']:.0%}):")
    best = None
    for t in np.round(np.arange(0.5, 0.99, 0.05), 2):
        approve = (df["marker_supported_frac"] >= t) & (df["unresolved_frac"] <= QUALITY_THRESHOLDS["max_unresolved_frac"])
        r = separation(df, approve)
        print(f"  {t:.2f}: {r}")
        if best is None or r["balanced_acc"] > best[1]["balanced_acc"]:
            best = (t, r)
    print(f"\nBest threshold: {best[0]:.2f} (balanced accuracy {best[1]['balanced_acc']}). "
          f"Current setting: {QUALITY_THRESHOLDS['min_marker_supported_frac']:.2f}. "
          "Set QUALITY_THRESHOLDS['min_marker_supported_frac'] in scomicsagent/tools.py.")
    out = Path("benchmarks/results/reviewer_calibration.csv")
    df.to_csv(out, index=False)
    print(f"Per-run table saved to {out}")


if __name__ == "__main__":
    main()
