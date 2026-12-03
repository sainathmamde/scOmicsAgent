"""How well does a ground-truth-free reward track accuracy, and how well does the model's own
self-assessment (the LLM reviewer's verdict) track either? No LLM calls.

For each saved run: compute the reward from the run's own output (no labels), then compare with
the run's true accuracy against published labels.

Reports:
  - Spearman(reward, accuracy) and per component
  - AUROC of reward for separating good runs (accuracy >= baseline - margin) from bad
  - the LLM reviewer's verdict: balanced accuracy vs good/bad, and AUROC of reward for predicting
    the reviewer's approve/revise (does the model's self-assessment follow the evidence?)

Usage:
  python benchmarks/reward_study.py --case data/liver2026_case.json --baseline 0.804 --case pbmc3k --baseline 0.938
"""
import argparse
import glob
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd

from scomicsagent import EvalCase
from scomicsagent.reward import compute_reward, panel_from_run

PBMC3K = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad", "", labels_csv="data/pbmc3k_labels.csv")


def auroc(score, label) -> float:
    s, y = np.asarray(score, float), np.asarray(label, bool)
    if y.all() or (~y).all():
        return float("nan")
    pos, neg = s[y], s[~y]
    return float(((pos[:, None] > neg[None, :]).sum() + 0.5 * (pos[:, None] == neg[None, :]).sum())
                 / (len(pos) * len(neg)))


def spearman(x, y) -> float:
    x, y = pd.Series(x, dtype=float), pd.Series(y, dtype=float)
    m = x.notna() & y.notna()
    return float(x[m].rank().corr(y[m].rank())) if m.sum() > 2 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", action="append", required=True)
    ap.add_argument("--baseline", action="append", type=float, required=True)
    ap.add_argument("--margin", type=float, default=0.02)
    ap.add_argument("--n-boot", type=int, default=5)
    a = ap.parse_args()
    rows = []
    for c, base in zip(a.case, a.baseline):
        case = PBMC3K if c == "pbmc3k" else EvalCase.from_json(c)
        n_loaded = ad.read_h5ad(case.data_path, backed="r").n_obs
        for d in sorted(glob.glob(f"benchmarks/results/{case.name}*/*/rep*/{case.name}")):
            d = Path(d)
            if not (d / "processed.h5ad").exists() or not (d / "scores.json").exists():
                continue
            s = json.loads((d / "scores.json").read_text())
            x = ad.read_h5ad(d / "processed.h5ad")
            ev = [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines()] if (d / "trace.jsonl").exists() else []
            batch = next((b for b in ("donor_id", "sample_id") if b in x.obs and x.obs[b].nunique() > 1), None)
            r = compute_reward(x, panel_from_run(x, ev), case.label_vocab or None, n_loaded, batch, a.n_boot)
            rv = json.loads((d / "reviews.json").read_text()) if (d / "reviews.json").exists() else []
            acc = s.get("label_accuracy")
            rows.append({"case": case.name, "run": "/".join(d.parts[-4:-1]), "accuracy": acc,
                         "good": acc is not None and acc >= base - a.margin, "reward": r["reward"],
                         **{f"c_{k}": v for k, v in r["components"].items()},
                         "panel_independence": r.get("panel_independence"),
                         "llm_verdict": rv[-1].get("verdict") if rv else None,
                         "gates_failed": "; ".join(r["gates_failed"]), "flags": "; ".join(r["flags"])})
            print(f"{rows[-1]['run']:32s} acc={acc}  reward={r['reward']}  {r['components']}  {r['flags'] or ''}")
    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("No runs found.")
    out = Path("benchmarks/results")
    df.to_csv(out / "reward_study.csv", index=False)

    lines = [f"Runs: {len(df)} ({int(df.good.sum())} good, {int((~df.good).sum())} bad)", "",
             "| Signal | Spearman with accuracy | AUROC good vs bad |", "|---|---|---|"]
    for col in ["reward"] + [c for c in df.columns if c.startswith("c_")]:
        lines.append(f"| {col.replace('c_', '')} | {spearman(df[col], df['accuracy']):+.2f} | "
                     f"{auroc(df[col].fillna(0), df['good']):.2f} |")
    llm = df["llm_verdict"] == "approve"
    if df["llm_verdict"].notna().any():
        tp = (llm & df.good).sum(); fn = (~llm & df.good).sum(); tn = (~llm & ~df.good).sum(); fp = (llm & ~df.good).sum()
        bal = 0.5 * (tp / max(tp + fn, 1) + tn / max(tn + fp, 1))
        lines += ["", f"LLM reviewer (self-assessment) vs good/bad: balanced accuracy {bal:.2f} "
                      f"({int(tp)}/{int(tp + fn)} good approved, {int(tn)}/{int(tn + fp)} bad rejected)",
                  f"Does the self-assessment follow the evidence? AUROC of reward for the reviewer's approvals: "
                  f"{auroc(df['reward'], llm):.2f} (0.5 = unrelated)"]
    flagged = df[df["flags"].str.len() > 0]
    if len(flagged):
        lines += ["", f"Circular-panel flags: {len(flagged)} run(s): mean accuracy "
                      f"{flagged['accuracy'].mean():.3f} vs {df.loc[~df.index.isin(flagged.index), 'accuracy'].mean():.3f}"]
    md = "\n".join(lines) + "\n"
    (out / "reward_study.md").write_text(md)
    print("\n" + md + f"\nPer-run table: {out / 'reward_study.csv'}")


if __name__ == "__main__":
    main()
