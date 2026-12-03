"""No-LLM baseline on PBMC 3k: run the scOmicsAgent tools at fixed settings and score.

This is the bar the agents have to beat. Two marker panels are compared:
- builtin: scOmicsAgent's generic immune panel (coarse names), mapped onto published names
- pbmc:    canonical PBMC markers at the published granularity
Usage: python benchmarks/pbmc3k/run_baseline.py
"""
import json
from pathlib import Path

import anndata as ad

from scomicsagent import EvalCase, Workspace, registry, score
from scomicsagent.tools import DEFAULT_MARKERS
from scomicsagent.evaluate import load_truth

OUT = Path("benchmarks/pbmc3k/results")
CASE = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad", "QC, cluster and annotate PBMC cell types",
                labels_csv="data/pbmc3k_labels.csv")

PBMC_PANEL = {
    "CD4 T cells": ["IL7R", "CCR7", "CD3D", "LDHB"],
    "CD8 T cells": ["CD8A", "CD8B", "CD3D"],
    "NK cells": ["GNLY", "NKG7", "GZMB", "PRF1"],
    "B cells": ["MS4A1", "CD79A", "CD79B"],
    "CD14+ Monocytes": ["CD14", "LYZ", "S100A8", "S100A9"],
    "FCGR3A+ Monocytes": ["FCGR3A", "MS4A7", "LST1"],
    "Dendritic cells": ["FCER1A", "CST3", "CLEC10A"],
    "Megakaryocytes": ["PPBP", "PF4"],
}
BUILTIN_MAP = {"T cell": "CD4 T cells", "CD8 T cell": "CD8 T cells", "NK cell": "NK cells",
               "B cell": "B cells", "Monocyte": "CD14+ Monocytes", "Dendritic cell": "Dendritic cells",
               "Platelet": "Megakaryocytes"}


def run(resolution, panel_name):
    ws = Workspace(out_dir=OUT / f"{panel_name}_res{resolution}")
    steps = [("load_data", {"path": CASE.data_path}), ("qc_summary", {"mito_prefix": "MT-"}),
             ("filter_cells", {}), ("normalize_hvg", {}), ("embed", {}),
             ("cluster", {"resolution": resolution}),
             ("annotate", {"marker_json": json.dumps(PBMC_PANEL if panel_name == "pbmc" else DEFAULT_MARKERS)})]
    log = {n: registry.call(n, a, ws) for n, a in steps}
    truth = load_truth(CASE, ws.adata.obs_names)
    s = score(ws.adata, truth, label_map=BUILTIN_MAP if panel_name == "builtin" else {},
              n_published=len(truth))
    viol = [v for v in ws.violations]
    return {"panel": panel_name, "resolution": resolution, "n_clusters": log["cluster"]["n_clusters"],
            "silhouette": log["cluster"]["silhouette"], **{k: v for k, v in s.items() if k != "per_class_recall"},
            "per_class_recall": s.get("per_class_recall"), "invariant_violations": viol}, ws


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for panel in ["builtin", "pbmc"]:
        for res in [0.3, 0.6, 1.0]:
            r, ws = run(res, panel)
            rows.append(r)
            print(f"{panel:8s} res={res}: {r['n_clusters']:2d} clusters  ARI={r['ari']:.3f}  "
                  f"NMI={r['nmi']:.3f}  acc={r['label_accuracy']:.3f}  macroF1={r['macro_f1']:.3f}  "
                  f"violations={len(r['invariant_violations'])}")
            if panel == "pbmc" and res == 0.6:
                registry.call("plot_umap", {"color": "cell_type"}, ws)
    (OUT / "baseline_scores.json").write_text(json.dumps(rows, indent=2))
    best = max(rows, key=lambda r: r["macro_f1"])
    print("\nbest:", best["panel"], best["resolution"], "per-class recall:")
    print(json.dumps(best["per_class_recall"], indent=1))
