"""Extra annotation tools: database enrichment, label transfer, CellTypist, consensus, final labels."""
import json

import numpy as np
import pytest

from conftest import make_pbmc_like
from scomicsagent import ToolError, Workspace, registry
from scomicsagent.annotation import labels_agree, labels_compatible

REF = {"T cells": ["CD3D", "CD3E", "IL7R", "TRAC"], "NK cells": ["NKG7", "GNLY", "KLRD1"],
       "B cells": ["MS4A1", "CD79A", "CD79B"], "Monocytes": ["CD14", "LYZ", "S100A8"],
       "Neurons": ["GENE1", "GENE2", "GENE3", "GENE4"]}
TRUTH_TO_REF = {"T cell": "T cells", "NK cell": "NK cells", "B cell": "B cells", "Monocyte": "Monocytes"}


def _prep(tmp_path, a, name="q.h5ad"):
    p = tmp_path / name
    a.write_h5ad(p)
    ws = Workspace(out_dir=tmp_path, reference=REF)
    for n, k in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                 ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 0.3})]:
        registry.call(n, k, ws)
    return ws


def _majority_truth(ws):
    return ws.adata.obs.groupby("leiden", observed=True)["truth"].agg(lambda s: s.value_counts().index[0])


def test_label_matching():
    assert labels_agree("CD14+ Monocytes", "Monocytes")
    assert not labels_agree("CD4 T cells", "T memory cells") and labels_compatible("CD4 T cells", "T memory cells")
    assert not labels_compatible("CD8 T cells", "NK cells")
    assert not labels_compatible("Unassigned", "T cells")


def test_reference_marker_scores_finds_types(tmp_path):
    ws = _prep(tmp_path, make_pbmc_like(seed=1))
    r = registry.call("reference_marker_scores", {"min_genes": 3, "n_top_markers": 50}, ws)
    truth = _majority_truth(ws)
    for cl, top in r["clusters"].items():
        if truth[cl] in TRUTH_TO_REF:
            assert top[0]["cell_type"] == TRUTH_TO_REF[truth[cl]], (cl, top)
    assert "reference_top" in ws.adata.obs
    only = registry.call("reference_marker_scores", {"min_genes": 3, "candidates": ["T cells", "B"]}, ws)
    assert only["n_types_tested"] == 2


def test_transfer_labels_and_guard(tmp_path):
    a = make_pbmc_like(seed=2)
    rng = np.random.default_rng(0)
    m = rng.random(a.n_obs) < 0.5
    ref = a[m].copy()
    ref.write_h5ad(tmp_path / "ref.h5ad")
    q = a[~m].copy()
    ws = _prep(tmp_path, q)
    r = registry.call("transfer_labels", {"reference_path": str(tmp_path / "ref.h5ad"), "label_key": "truth"}, ws)
    obs = ws.adata.obs
    acc = (obs.transfer_label.astype(str) == obs.truth.astype(str)).mean()
    assert acc > 0.9 and r["genes_used"] > 0
    with pytest.raises(ToolError, match="dataset being analyzed"):
        registry.call("transfer_labels", {"reference_path": str(tmp_path / "q.h5ad"), "label_key": "truth"}, ws)
    with pytest.raises(ToolError, match="not in the reference"):
        registry.call("transfer_labels", {"reference_path": str(tmp_path / "ref.h5ad"), "label_key": "nope"}, ws)


def test_celltypist_with_local_model(tmp_path):
    celltypist = pytest.importorskip("celltypist")
    import scanpy as sc
    a = make_pbmc_like(seed=3)
    a = a[a.obs.truth != "junk"].copy()
    train = a.copy()
    sc.pp.normalize_total(train, target_sum=1e4)
    sc.pp.log1p(train)
    # build the model directly: celltypist.train passes multi_class, which new scikit-learn rejects
    from celltypist.models import Model
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    X = train.X.toarray()
    scaler = StandardScaler().fit(X)
    clf = LogisticRegression(max_iter=500).fit(scaler.transform(X), train.obs.truth.astype(str).values)
    clf.features = train.var_names.values
    Model(clf, scaler, {"date": "", "details": "toy", "url": "", "source": "", "version": "",
                        "number_celltypes": len(clf.classes_)}).write(str(tmp_path / "toy.pkl"))
    ws = _prep(tmp_path, a)
    r = registry.call("celltypist_annotate", {"model": str(tmp_path / "toy.pkl")}, ws)
    truth = _majority_truth(ws)
    assert all(r["clusters"][cl]["label"] == truth[cl] for cl in r["clusters"])


def test_compare_then_label_clusters(tmp_path):
    a = make_pbmc_like(seed=4)
    ws = _prep(tmp_path, a)
    registry.call("reference_marker_scores", {"min_genes": 3, "n_top_markers": 50}, ws)
    ws.adata.obs["transfer_label"] = ws.adata.obs.truth.map(lambda t: TRUTH_TO_REF.get(t, "Unassigned")).astype("category")
    c = registry.call("compare_annotations", {}, ws)
    assert c["columns"] == ["transfer_label", "reference_top"] and c["agreeing_cell_frac"] > 0.8
    labels = {cl: v["labels"]["reference_top"] for cl, v in c["clusters"].items()}
    with pytest.raises(ToolError, match="Missing"):
        registry.call("label_clusters", {"labels_json": json.dumps(dict(list(labels.items())[:-1]))}, ws)
    out = registry.call("label_clusters", {"labels_json": json.dumps(labels)}, ws)
    assert out["panel_source"] == "reference"
    assert registry.call("quality_report", {}, ws)["recommended_verdict"] == "approve"
    with pytest.raises(ToolError, match="No reference markers"):
        registry.call("label_clusters", {"labels_json": json.dumps({k: "Mystery cells" for k in labels})}, ws)
