"""Doublet benchmark: plant doublets with known identity into real data and score each method.

Planted doublets sum the raw counts of two cells of different published types. The data already
contain real, unlabeled doublets, so precision is a lower bound and recall is the cleaner number.
Reports AUC (ranking), and recall when each method calls as many cells as were planted.

Usage:
  python benchmarks/doublet_bench.py --case pbmc3k --seeds 0,1,2
  python benchmarks/doublet_bench.py --case data/liver2026_case.json --batch-key donor_id --seeds 0,1,2
"""
import argparse
import sys
import tempfile
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).parent))
from run_repeats import PBMC3K  # noqa: E402

from scomicsagent import EvalCase, Workspace, registry  # noqa: E402
from scomicsagent.doublets import call_top  # noqa: E402
from scomicsagent.evaluate import load_truth  # noqa: E402
from scomicsagent.traps import plant_traps  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="pbmc3k")
    ap.add_argument("--batch-key", default="", help="obs column with samples (doublets planted within one sample)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--frac", type=float, default=0.04, help="planted doublets as a fraction of cells")
    ap.add_argument("--out", default="benchmarks/results/doublets")
    a = ap.parse_args()
    case = PBMC3K if a.case == "pbmc3k" else EvalCase.from_json(a.case)
    base = ad.read_h5ad(case.data_path)
    base.obs["ct_pub"] = load_truth(case, base.obs_names).reindex(base.obs_names).astype(str).values
    mito = "mt-" if "'mt-'" in case.goal else "MT-"
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        t = plant_traps(base, "ct_pub", a.batch_key or None, frac=a.frac, seed=seed, kinds=("doublets",))
        t.obs = t.obs.drop(columns=["ct_pub"])
        d = Path(tempfile.mkdtemp())
        t.write_h5ad(d / "t.h5ad")
        for method in ("scrublet", "doubletfinder", "consensus"):
            ws = Workspace(out_dir=d)
            for n, k in [("load_data", {"path": str(d / "t.h5ad")}), ("qc_summary", {"mito_prefix": mito}),
                         ("filter_cells", {"min_genes": 200, "max_genes": 10**9, "max_pct_mt": 100})]:
                registry.call(n, k, ws)
            bk = a.batch_key if a.batch_key and a.batch_key in ws.adata.obs else ""
            r = registry.call("detect_doublets", {"method": method, "batch_key": bk}, ws)
            obs = ws.adata.obs
            truth = (obs.trap == "doublets").values
            score = obs.doublet_score.values
            matched = call_top(score, int(truth.sum()))
            pred = obs.predicted_doublet.values
            rows.append({"seed": seed, "method": method, "n_cells": len(obs), "planted": int(truth.sum()),
                         "auc": roc_auc_score(truth, score),
                         "recall_matched": (matched & truth).sum() / truth.sum(),
                         "called_expected_rate": int(pred.sum()),
                         "recall_expected_rate": (pred & truth).sum() / truth.sum()})
            print(f"seed {seed} {method:<13} AUC {rows[-1]['auc']:.3f}  recall@planted {rows[-1]['recall_matched']:.2f}"
                  f"  recall@10x-rate ({pred.sum()} calls) {rows[-1]['recall_expected_rate']:.2f}", flush=True)
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{case.name}_doublets.csv", index=False)
    g = df.groupby("method", sort=False)
    lines = [f"Doublet benchmark on {case.name}: {df.seed.nunique()} seeds, {int(df.planted.iloc[0])} planted doublets "
             f"among {int(df.n_cells.iloc[0])} cells.", "",
             "| Method | AUC | Recall, calling as many as planted | Recall at the 10x expected rate |", "|---|---|---|---|"]
    for m, x in g:
        f = lambda c: f"{x[c].mean():.3f} ± {x[c].std(ddof=1) if len(x) > 1 else 0:.3f}"
        lines.append(f"| {m} | {f('auc')} | {f('recall_matched')} | {f('recall_expected_rate')} |")
    md = "\n".join(lines) + "\n"
    (out / f"{case.name}_doublets.md").write_text(md)
    print("\n" + md)


if __name__ == "__main__":
    main()
