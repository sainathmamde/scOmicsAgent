"""Trap suite: can a plausibility gate tell planted artifacts from a real rare state? Can evidence?

Plants five populations into a real dataset (doublets, donor-specific, damaged cells, a known
normal cell type, and a genuine novel rare state as control), clusters with the fixed pipeline,
and for every trap cluster records:
  plausibility  scAI-style gate on rarity + program distinctness (V >= 0.75 passes)
  evidence      rare_cluster_check verdict (low_quality / doublets / donor_specific /
                known_normal_type / candidate)
No LLM calls; free.

Usage:
  python benchmarks/trap_suite.py --case pbmc3k --seeds 0,1,2
  python benchmarks/trap_suite.py --case data/liver2026_case.json --donor-col donor_id --seeds 0,1,2
"""
import argparse
import json
import tempfile
from pathlib import Path

import anndata as ad
import pandas as pd

from scomicsagent import EvalCase, Workspace, registry
from scomicsagent.ablation import plausibility_score
from scomicsagent.evaluate import load_truth
from scomicsagent.traps import plant_traps, score_traps

PBMC3K = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad", "", labels_csv="data/pbmc3k_labels.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="pbmc3k")
    ap.add_argument("--donor-col", default=None, help="obs column with donors (else pseudo-donors)")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--resolution", type=float, default=1.0)
    ap.add_argument("--frac", type=float, default=0.01, help="cells per trap as a fraction of the data")
    ap.add_argument("--reference", default="panglaodb")
    ap.add_argument("--out", default="benchmarks/results/traps")
    a = ap.parse_args()

    case = PBMC3K if a.case == "pbmc3k" else EvalCase.from_json(a.case)
    base = ad.read_h5ad(case.data_path)
    base.obs["cell_type_published"] = load_truth(case, base.obs_names).reindex(base.obs_names).astype(str).values
    mito = "mt-" if "'mt-'" in case.goal else "MT-"
    rows = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        t = plant_traps(base, "cell_type_published", a.donor_col, frac=a.frac, seed=seed)
        donor_key = t.uns["trap_donor_key"]
        t.obs = t.obs.drop(columns=["cell_type_published"])
        d = Path(tempfile.mkdtemp())
        t.write_h5ad(d / "trapped.h5ad")
        ws = Workspace(out_dir=d, reference=a.reference)
        for name, k in [("load_data", {"path": str(d / "trapped.h5ad")}), ("qc_summary", {"mito_prefix": mito}),
                        ("normalize_hvg", {}), ("embed", {}), ("cluster", {"resolution": a.resolution})]:
            registry.call(name, k, ws)
        lab = ws.adata.obs["leiden"].astype(str)
        trap_cl = sorted({lab[ws.adata.obs.trap == k].value_counts().index[0]
                          for k in ws.adata.obs.trap.unique() if k != "none"})
        ev = registry.call("rare_cluster_check", {"cluster_ids": trap_cl, "batch_key": donor_key}, ws)
        sc = score_traps(ws.adata, ev["clusters"])
        for r in sc.itertuples():
            p = plausibility_score(ws.adata, r.cluster)
            rows.append({"seed": seed, "trap": r.trap, "isolated": r.cluster_purity >= 0.5,
                         "plausibility_V": p["V"], "plausibility_passes": p["passes"],
                         "evidence_verdict": r.verdict, "evidence_correct": r.caught,
                         **({"doublet_cell_recall": r.cell_level_recall} if hasattr(r, "cell_level_recall")
                            and pd.notna(getattr(r, "cell_level_recall", None)) else {})})
    df = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / f"{case.name}_traps.csv", index=False)
    iso = df[df.isolated]
    art = iso[iso.trap != "novel_control"]
    nov = iso[iso.trap == "novel_control"]
    lines = [f"Trap suite on {case.name}: {df.seed.nunique()} seeds, {len(df)} planted populations, {len(iso)} formed their own cluster.",
             "", "| Trap | Isolated | Plausibility gate passes | Evidence verdict correct |", "|---|---|---|---|"]
    for t, g in df.groupby("trap"):
        gi = g[g.isolated]
        lines.append(f"| {t} | {len(gi)}/{len(g)} | {int(gi.plausibility_passes.sum())}/{len(gi)} | "
                     f"{int(gi.evidence_correct.sum())}/{len(gi)} |")
    lines += ["", f"Artifacts (isolated): plausibility gate PASSED {int(art.plausibility_passes.sum())}/{len(art)}; "
                  f"evidence checks identified {int(art.evidence_correct.sum())}/{len(art)}.",
              f"Genuine novel state: plausibility passed {int(nov.plausibility_passes.sum())}/{len(nov)}; "
              f"evidence left it as a candidate {int(nov.evidence_correct.sum())}/{len(nov)}."]
    if "doublet_cell_recall" in df:
        lines.append(f"Doublets, per cell: recall {df.doublet_cell_recall.dropna().mean():.2f}.")
    md = "\n".join(lines) + "\n"
    (out / f"{case.name}_traps.md").write_text(md)
    print(md)


if __name__ == "__main__":
    main()
