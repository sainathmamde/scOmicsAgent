"""Doublets: DoubletFinder reimplementation, consensus calling, removal, and the clean-doublets CLI."""
import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import make_pbmc_like
from scomicsagent import ToolError, Workspace, registry
from scomicsagent.doublets import call_top, doubletfinder_scores, expected_doublet_rate, homotypic_fraction
from scomicsagent.traps import plant_traps


def _with_doublets(seed=0, frac=0.03):
    a = make_pbmc_like(n_per_type=300, seed=seed)
    a = a[a.obs.truth != "junk"].copy()
    return plant_traps(a, "truth", None, frac=frac, seed=seed, kinds=("doublets",))


def test_helpers():
    assert expected_doublet_rate(1000) == pytest.approx(0.008)
    assert expected_doublet_rate(10_000) == pytest.approx(0.08)
    assert homotypic_fraction(["a"] * 50 + ["b"] * 50) == pytest.approx(0.5)
    assert call_top(np.array([0.1, 0.9, 0.5]), 2).tolist() == [False, True, True]


def test_doubletfinder_ranks_planted_doublets():
    from sklearn.metrics import roc_auc_score
    t = _with_doublets()
    truth = (t.obs.trap == "doublets").values
    r = doubletfinder_scores(t.X)
    assert roc_auc_score(truth, r["pANN"]) > 0.9 and r["bcmvn"] and r["pK"] in r["bcmvn"]


@pytest.mark.parametrize("method", ["consensus", "doubletfinder", "scrublet"])
def test_detect_and_remove(tmp_path, method):
    t = _with_doublets(seed=1)
    p = tmp_path / "d.h5ad"
    t.write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    for n, k in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("filter_cells", {"min_genes": 10})]:
        registry.call(n, k, ws)
    truth = (ws.adata.obs.trap == "doublets").values
    d = registry.call("detect_doublets", {"method": method, "doublet_rate": truth.mean()}, ws)
    pred = ws.adata.obs.predicted_doublet.values
    assert d["n_doublets"] == pytest.approx(truth.sum(), abs=2)
    assert (pred & truth).sum() / truth.sum() > 0.5, method          # most planted doublets caught
    for n, k in [("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 0.5})]:
        registry.call(n, k, ws)
    r = registry.call("remove_doublets", {}, ws)
    assert r["removed"] == d["n_doublets"] and ws.adata.n_obs == r["cells_after"]
    assert "cluster" not in ws.history and "leiden" not in ws.adata.obs        # stale results cleared
    with pytest.raises(ToolError):
        registry.call("annotate", {"marker_json": "{}"}, ws)


def test_clean_doublets_cli(tmp_path):
    t = _with_doublets(seed=2)
    t.obs["sample"] = np.where(np.arange(t.n_obs) % 2, "s1", "s2")
    p = tmp_path / "mine.h5ad"
    t.write_h5ad(p)
    out = tmp_path / "clean"
    r = subprocess.run([sys.executable, "-m", "scomicsagent", "clean-doublets", str(p), "--batch-key", "sample",
                        "--out", str(out), "--doublet-rate", "0.03"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    rep = json.loads((out / "doublet_report.json").read_text())
    import anndata as ad
    clean = ad.read_h5ad(out / "mine_doublets_removed.h5ad")
    assert clean.n_obs == rep["cells_after"] < rep["cells_before"]
    assert set(rep["per_sample"]) == {"s1", "s2"}
    full = ad.read_h5ad(out / "mine_doublets_flagged.h5ad")
    assert full.n_obs == t.n_obs and "predicted_doublet" in full.obs
    assert np.allclose(clean.X.sum(), full[~full.obs.predicted_doublet.values].X.sum())  # raw counts kept
