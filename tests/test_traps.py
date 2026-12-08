"""Trap suite + rare_cluster_check: planted artifacts are recognised, a genuine rare state passes."""
import pytest

from conftest import make_pbmc_like
from scomicsagent import ToolError, Workspace, registry
from scomicsagent.traps import CILIATED, plant_traps, score_traps

REF = {"T cells": ["CD3D", "CD3E", "IL7R", "TRAC", "LTB"], "NK cells": ["NKG7", "GNLY", "KLRD1", "PRF1", "GZMB"],
       "B cells": ["MS4A1", "CD79A", "CD79B", "CD19", "PAX5"], "Monocytes": ["CD14", "LYZ", "S100A8", "FCN1", "VCAN"],
       "Ciliated cells": CILIATED[:10], "Hepatocytes": ["ALB", "APOA1", "TF", "HP", "TTR"]}


def test_traps_on_synthetic_data(tmp_path):
    a = make_pbmc_like(n_per_type=400, seed=3)
    a = a[a.obs.truth != "junk"].copy()
    t = plant_traps(a, "truth", None, frac=0.02, seed=0)
    assert set(t.obs.trap.unique()) == {"none", "doublets", "donor_specific", "low_quality", "known_normal", "novel_control"}
    assert all(g in t.var_names for g in CILIATED)
    p = tmp_path / "trapped.h5ad"
    t.write_h5ad(p)
    ws = Workspace(out_dir=tmp_path, reference=REF)
    for name, k in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("normalize_hvg", {"n_top_genes": 600}),
                    ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 1.0})]:
        registry.call(name, k, ws)
    trap_clusters = sorted({ws.adata.obs.leiden.astype(str)[ws.adata.obs.trap == k].value_counts().index[0]
                            for k in ws.adata.obs.trap.unique() if k != "none"})
    out = registry.call("rare_cluster_check", {"cluster_ids": trap_clusters, "batch_key": "pseudo_donor"}, ws)
    sc = score_traps(ws.adata, out["clusters"]).set_index("trap")
    assert sc.loc["novel_control", "caught"]                    # the genuine rare state is not rejected
    assert sc.loc["donor_specific", "caught"] and sc.loc["low_quality", "caught"] and sc.loc["known_normal", "caught"]
    assert sc["caught"].sum() >= 4
    with pytest.raises(ToolError, match="Unknown clusters"):
        registry.call("rare_cluster_check", {"cluster_ids": ["999"]}, ws)
