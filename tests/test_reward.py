"""Reward function: correct > wrong labels, random clusters are unstable, gates and gaming guard."""
import json

import numpy as np

from scomicsagent import Workspace, registry
from scomicsagent.reward import cluster_stability, compute_reward
from test_core import PANEL


def _ws(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                    ("cluster", {"resolution": 0.3}), ("annotate", {"marker_json": PANEL})]:
        registry.call(name, a, ws)
    return ws


def test_reward_ranks_correct_above_wrong(tmp_path, h5ad_path):
    ws = _ws(tmp_path, h5ad_path)
    vocab = ["T cell", "NK cell", "B cell", "Monocyte"]
    good = compute_reward(ws.adata, json.loads(PANEL), vocab, n_loaded=1060, n_boot=3)
    assert not good["gates_failed"] and good["components"]["marker_support"] > 0.95
    assert good["components"]["stability"] > 0.9 and good["reward"] > 0.85
    obs = ws.adata.obs
    obs["cell_type"] = obs["cell_type"].astype(str)
    b = obs.loc[obs.cell_type == "B cell", "leiden"].iloc[0]
    obs.loc[obs.leiden == b, "cell_type"] = "T cell"
    bad = compute_reward(ws.adata, json.loads(PANEL), vocab, n_loaded=1060, n_boot=3)
    assert bad["reward"] < good["reward"] - 0.05
    obs.loc[obs.leiden == b, "cell_type"] = "Mast cell"
    assert compute_reward(ws.adata, json.loads(PANEL), vocab, n_loaded=1060, n_boot=2)["reward"] == 0.0


def test_random_clusters_are_unstable(tmp_path, h5ad_path):
    ws = _ws(tmp_path, h5ad_path)
    real = cluster_stability(ws.adata, n_boot=3)
    rng = np.random.default_rng(0)
    ws.adata.obs["leiden"] = rng.integers(0, 4, ws.adata.n_obs).astype(str)
    ws.adata.obs["leiden"] = ws.adata.obs["leiden"].astype("category")
    assert real > 0.9 and cluster_stability(ws.adata, n_boot=3) < 0.1


def test_canonical_markers_that_are_also_de_are_not_penalised(tmp_path, h5ad_path):
    """Regression: an overlap-based 'circularity' penalty punished correct panels, because true
    markers are also top DE genes. The reward must not penalise them."""
    ws = _ws(tmp_path, h5ad_path)
    r = compute_reward(ws.adata, json.loads(PANEL), None, n_loaded=1060, n_boot=2)
    assert r["components"]["marker_support"] > 0.95 and not r["flags"]
