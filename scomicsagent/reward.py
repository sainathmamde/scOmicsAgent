"""A ground-truth-free reward for single-cell annotation runs.

The reward uses only the run's own output: no published labels. It is meant to be (a) the
signal the reviewer approves on, (b) a training/selection signal for agents, and (c) a yardstick
for how well a model's self-assessment tracks scientific correctness. Its agreement with true
accuracy is measured on benchmark runs (benchmarks/reward_study.py), never fitted to it.

Components (each in [0, 1]):
  marker_support   share of cells whose label's markers are detected, enriched, and fit at
                   least as well as any other type's (tools.marker_support)
  stability        mean ARI between the run's clusters and Leiden re-run on random 80% subsets
                   of its own kNN graph (same resolution): are the clusters reproducible?
  resolved         1 - share of cells labelled 'Unresolved'
  batch_mixing     neighbour batch entropy on the clustering graph (only if a batch key is given)

Gates (reward is 0 if any fails): labels present, no labels outside the allowed vocabulary,
QC retention >= 0.5. Retention is a floor, not something to maximise (keeping every cell
would otherwise score best).

On gaming: marker support can be inflated by building the panel from the clusters' own DE
genes. Overlap with DE genes alone does NOT show this, because genuine canonical markers are
also top DE genes (that is what makes them markers); penalising overlap punished correct panels
in testing. Circularity is about provenance: a gene picked only because it was DE, with no prior
support as a marker of that type. That needs a reference marker database, so it is handled by
reference markers (knowledge.py): when a reference is supplied, marker support is judged against
the reference markers for each label, and a large gap between own-panel and reference support is
flagged. The trace-based `circular_panel` flag in failures.py reports provenance.

Weights are fixed a priori (marker 0.5, stability 0.3, resolved 0.2; batch mixing takes 0.15
from marker support when present) rather than tuned on accuracy.
"""
from __future__ import annotations

import json

import numpy as np

WEIGHTS = {"marker_support": 0.5, "stability": 0.3, "resolved": 0.2}
WEIGHTS_WITH_BATCH = {"marker_support": 0.35, "stability": 0.3, "resolved": 0.2, "batch_mixing": 0.15}


def cluster_stability(adata, n_boot: int = 5, frac: float = 0.8, seed: int = 0) -> float:
    """Mean ARI between the run's clusters and Leiden on random subsets of the same kNN graph."""
    import anndata as ad_module
    import scanpy as sc
    from sklearn.metrics import adjusted_rand_score
    if "connectivities" not in adata.obsp or "leiden" not in adata.obs:
        return float("nan")
    res = float(adata.uns.get("cluster_resolution", 1.0))
    labels = adata.obs["leiden"].astype(str).values
    C = adata.obsp["connectivities"].tocsr()
    D = adata.obsp["distances"].tocsr() if "distances" in adata.obsp else C
    rng = np.random.default_rng(seed)
    aris = []
    for _ in range(n_boot):
        idx = np.sort(rng.choice(adata.n_obs, int(frac * adata.n_obs), replace=False))
        sub = ad_module.AnnData(np.zeros((len(idx), 1), dtype=np.float32))
        sub.obsp["connectivities"] = C[idx][:, idx]
        sub.obsp["distances"] = D[idx][:, idx]
        sub.uns["neighbors"] = {"connectivities_key": "connectivities", "distances_key": "distances",
                                "params": {"method": "umap"}}
        sc.tl.leiden(sub, resolution=res, flavor="igraph", n_iterations=2, directed=False,
                     random_state=int(rng.integers(1e9)), key_added="b")
        aris.append(adjusted_rand_score(labels[idx], sub.obs["b"].values))
    return float(np.mean(aris))


def panel_independence(adata, panel: dict, top_n: int = 10) -> float:
    """Share of panel genes that are NOT among any cluster's top-N DE genes (recomputed here)."""
    import scanpy as sc
    genes = {g for gs in panel.values() for g in gs if g in adata.var_names}
    if not genes or "leiden" not in adata.obs or adata.obs["leiden"].nunique() < 2:
        return float("nan")
    tmp = adata.copy()
    layer = "lognorm" if "lognorm" in tmp.layers else None
    sc.tl.rank_genes_groups(tmp, "leiden", method="t-test", use_raw=False, layer=layer, n_genes=top_n)
    de = set()
    for g in tmp.obs["leiden"].cat.categories:
        de |= set(sc.get.rank_genes_groups_df(tmp, group=g).head(top_n)["names"])
    return float(len(genes - de) / len(genes))


def compute_reward(adata, panel: dict | None, allowed: list | None = None, n_loaded: int | None = None,
                   batch_key: str | None = None, n_boot: int = 5, reference=None) -> dict:
    """reference: None, 'panglaodb', a GMT path or a {cell type: genes} dict. When given and it
    covers at least half the cells, marker support is judged against the REFERENCE markers for
    each label instead of the agent's own panel (which can be self-consistent but wrong)."""
    from .knowledge import load_reference, reference_support
    from .tools import graph_mixing, marker_support
    out: dict = {"gates_failed": [], "flags": []}
    if "cell_type" not in adata.obs:
        out["gates_failed"].append("no labels")
    else:
        labs = set(adata.obs["cell_type"].astype(str))
        if allowed:
            off = sorted(l for l in labs - set(allowed) if not l.startswith("Unresolved"))
            if off:
                out["gates_failed"].append(f"labels outside vocabulary: {off}")
    if n_loaded:
        out["retention"] = round(adata.n_obs / n_loaded, 3)
        if out["retention"] < 0.5:
            out["gates_failed"].append(f"retention {out['retention']}")
    comp = {}
    own = marker_support(adata, panel)["supported_frac"] if ("cell_type" in adata.obs and panel) else 0.0
    comp["marker_support"] = own
    ref = load_reference(reference)
    if ref is not None and "cell_type" in adata.obs:
        rs = reference_support(adata, ref)
        out["reference"] = {"supported_frac": None if np.isnan(rs["supported_frac"]) else round(rs["supported_frac"], 3),
                            "coverage": round(rs["coverage"], 3), "unmapped_labels": rs["unmapped_labels"]}
        if rs["coverage"] >= 0.5 and not np.isnan(rs["supported_frac"]):
            out["own_panel_support"] = round(own, 3)
            comp["marker_support"] = rs["supported_frac"]
            if own - rs["supported_frac"] > 0.3:
                out["flags"].append("own panel supports labels the reference does not (possible circular "
                                    "or swapped panel)")
    st = cluster_stability(adata, n_boot=n_boot)
    comp["stability"] = 0.0 if np.isnan(st) else max(0.0, st)
    ct = adata.obs["cell_type"].astype(str) if "cell_type" in adata.obs else None
    comp["resolved"] = float(1 - ct.str.startswith("Unresolved").mean()) if ct is not None else 0.0
    w = WEIGHTS
    if batch_key and batch_key in adata.obs and "distances" in adata.obsp:
        comp["batch_mixing"] = graph_mixing(adata, batch_key)
        w = WEIGHTS_WITH_BATCH
    out["components"] = {k: round(float(v), 3) for k, v in comp.items()}
    out["reward"] = 0.0 if out["gates_failed"] else round(float(sum(w[k] * comp[k] for k in w)), 3)
    return out


def panel_from_run(adata, trace_events: list[dict] | None = None) -> dict | None:
    if "annotate_panel" in adata.uns:
        return json.loads(adata.uns["annotate_panel"])
    panel = None
    for ev in trace_events or []:
        if ev.get("kind") == "tool_call" and ev.get("name") == "annotate" and ev["input"].get("marker_json"):
            try:
                panel = json.loads(ev["input"]["marker_json"])
            except json.JSONDecodeError:
                pass
    return panel
