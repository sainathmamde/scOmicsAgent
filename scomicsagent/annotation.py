"""Extra cell-type annotation tools: independent lines of evidence plus a consensus step.

  reference_marker_scores  marker-overlap enrichment of every cluster against PanglaoDB (default)
  transfer_labels          kNN label transfer from a labeled reference dataset (h5ad)
  celltypist_annotate      CellTypist pretrained models (optional dependency)
  compare_annotations      per-cluster agreement between annotation columns
  label_clusters           set final labels per cluster, with markers so quality_report can check them

The first three only write their own obs columns; none of them overwrites `cell_type`. The agent
compares them with compare_annotations and then commits labels with annotate or label_clusters.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .tools import ToolError, Workspace, _r, inv_annotation, registry


# --------------------------------------------------------------------------- helpers

def _lognorm(ad):
    return ad.layers["lognorm"] if "lognorm" in ad.layers else ad.X


def _cluster_means(ad, genes: list[str], key: str = "leiden") -> pd.DataFrame:
    import scipy.sparse as sp
    X = _lognorm(ad)
    gidx = [ad.var_names.get_loc(g) for g in genes]
    labels = ad.obs[key].astype(str)
    rows = {}
    for cl in sorted(labels.unique(), key=lambda c: (len(c), c)):
        sub = X[(labels == cl).values][:, gidx]
        rows[cl] = np.asarray(sub.mean(0)).ravel() if sp.issparse(sub) else np.asarray(sub).mean(0)
    return pd.DataFrame(rows, index=genes).T


def labels_agree(a: str, b: str) -> bool:
    """Same cell type up to wording: normalized names equal, or one's tokens contain the other's
    ('CD14+ Monocytes' ~ 'Classical monocytes', 'T cells' ~ 'CD4 T cells')."""
    from .evaluate import _norm
    if not a or not b or a.startswith(("Unresolved", "Unassigned")) or b.startswith(("Unresolved", "Unassigned")):
        return False
    na, nb = _norm(a), _norm(b)
    if na == nb:
        return True
    ta, tb = set(na.split()), set(nb.split())
    return bool(ta and tb) and (ta <= tb or tb <= ta)


_GENERIC = {"cell", "cd4", "cd8", "cd14", "cd16", "naive", "memory", "effector", "activated", "classical",
            "non", "intermediate", "mature", "immature", "progenitor", "resident", "positive", "negative"}


def labels_compatible(a: str, b: str) -> bool:
    """Same lineage at different detail: share a non-generic word ('CD4 T cells' ~ 'T memory cells',
    'B cells naive' ~ 'Memory B cells'), but not 'CD8 T cells' vs 'NK cells'."""
    from .evaluate import _norm
    if labels_agree(a, b):
        return True
    if not a or not b or a.startswith(("Unresolved", "Unassigned")) or b.startswith(("Unresolved", "Unassigned")):
        return False
    ta = set(_norm(a).split()) - _GENERIC
    tb = set(_norm(b).split()) - _GENERIC
    return bool(ta & tb)


def cluster_majority(ad, col: str, key: str = "leiden") -> dict:
    """{cluster: {"label": majority label, "frac": share of the cluster's cells}}."""
    out = {}
    for cl, g in ad.obs.groupby(key, observed=True)[col]:
        vc = g.astype(str).value_counts()
        out[str(cl)] = {"label": vc.index[0], "frac": _r(vc.iloc[0] / vc.sum())}
    return out


def _resolve_reference(ws: Workspace, reference: str):
    from .knowledge import load_reference
    ref = load_reference(reference or ws.reference or "panglaodb")
    if not ref:
        raise ToolError("No marker reference available.")
    return ref


# --------------------------------------------------------------------------- tools

@registry.register(
    "Rank every cluster against a marker database (PanglaoDB by default, ~170 cell types) without "
    "writing labels. Takes each cluster's top marker genes (detected in >=20% of its cells, ranked by "
    "z-score across clusters) and tests their overlap with each cell type's markers (hypergeometric). "
    "Returns the top types per cluster with -log10 p and the overlapping genes. Use it for unbiased "
    "candidates, especially in tissues you know less well; restrict to plausible types with "
    "`candidates` (names or fragments, e.g. ['hepatocyte', 'Kupffer', 'endothelial']).",
    {"candidates": "Cell types to consider (default: all types in the reference)",
     "top_k": "Candidates to report per cluster (default 3)",
     "n_top_markers": "Cluster marker genes used for the overlap test (default 200)",
     "min_genes": "Skip reference types with fewer markers than this in the data (default 5)",
     "reference": "'panglaodb', a GMT path, or empty for the workspace reference"},
    modality="rna", requires=["cluster"])
def reference_marker_scores(ws: Workspace, candidates: list | None = None, top_k: int = 3,
                            n_top_markers: int = 200, min_genes: int = 5, reference: str = "") -> dict:
    import scipy.sparse as sp
    from scipy.stats import hypergeom
    from .evaluate import _norm
    ad = ws.adata
    ref = _resolve_reference(ws, reference)
    X = _lognorm(ad)
    det = np.asarray((X > 0).mean(0)).ravel()
    univ = ad.var_names[det >= 0.01]
    U = set(univ)
    types = {t: [g for g in gs if g in U] for t, gs in ref.items()}
    types = {t: gs for t, gs in types.items() if len(gs) >= min_genes}
    if candidates:
        want = [set(_norm(c).split()) for c in candidates]
        types = {t: gs for t, gs in types.items()
                 if any(w and (w <= set(_norm(t).split()) or set(_norm(t).split()) <= w) for w in want)}
        if not types:
            raise ToolError(f"No reference type matches {candidates} with >= {min_genes} markers in the data.")
    gi = [ad.var_names.get_loc(g) for g in univ]
    labels = ad.obs["leiden"].astype(str)
    cls = sorted(labels.unique(), key=lambda c: (len(c), c))
    M, F = [], []
    for c in cls:
        sub = X[(labels == c).values][:, gi]
        M.append(np.asarray(sub.mean(0)).ravel())
        F.append(np.asarray((sub > 0).mean(0)).ravel())
    M = pd.DataFrame(M, index=cls, columns=univ)
    F = pd.DataFrame(F, index=cls, columns=univ)
    Z = ((M - M.mean()) / M.std(ddof=0).replace(0, np.nan)).fillna(0)
    N, n = len(U), int(n_top_markers)
    out, best = {}, {}
    for c in cls:
        z = Z.loc[c].where(F.loc[c] >= 0.2, -np.inf)
        top = set(z.sort_values(ascending=False).index[:n])
        res = []
        for t, gs in types.items():
            hit = [g for g in gs if g in top]
            p = hypergeom.sf(len(hit) - 1, N, len(gs), n) if hit else 1.0
            res.append((-np.log10(max(p, 1e-300)), t, hit))
        res.sort(key=lambda x: -x[0])
        out[c] = [{"cell_type": t, "neg_log10_p": _r(sc_, 1), "n_overlap": len(h),
                   "overlap_genes": sorted(h, key=lambda g: -Z.loc[c, g])[:6]} for sc_, t, h in res[:int(top_k)]]
        best[c] = res[0][1] if res[0][0] >= 2 else "Unassigned"
    ad.obs["reference_top"] = labels.map(best).astype("category")
    weak = [c for c, v in out.items() if v[0]["neg_log10_p"] < 2]
    return {"n_types_tested": len(types), "clusters": out, "weak_clusters": weak,
            "note": "Candidates only; confirm with marker_table before labeling. Database names are "
                    "generic ('T cells' covers CD4 and CD8). Weak clusters (p > 0.01) may be rare types, "
                    "doublets or low quality: check with rare_cluster_check."}


@registry.register(
    "Transfer labels from a labeled REFERENCE dataset (h5ad with a cell-type column) to the query by "
    "projecting both onto the reference's PCA and voting among the k nearest reference cells. Writes "
    "obs 'transfer_label' and 'transfer_confidence' and reports each cluster's majority label. Cells "
    "whose top label gets under min_confidence of the votes become 'Unassigned'. The reference must "
    "be a different dataset from the one being analyzed (same tissue and species, ideally).",
    {"reference_path": "Path to the labeled reference .h5ad (raw counts or log-normalized)",
     "label_key": "obs column in the reference holding cell types",
     "k": "Neighbors that vote (default 15)",
     "n_pcs": "Reference PCs (default 40)",
     "min_confidence": "Vote share below which a cell is 'Unassigned' (default 0.5)"},
    modality="rna", requires=["normalize_hvg"])
def transfer_labels(ws: Workspace, reference_path: str, label_key: str, k: int = 15, n_pcs: int = 40,
                    min_confidence: float = 0.5) -> dict:
    import anndata as ad_
    import scanpy as sc
    import scipy.sparse as sp
    from sklearn.neighbors import NearestNeighbors
    q = ws.adata
    p = Path(reference_path)
    if not p.exists():
        raise ToolError(f"Reference not found: {reference_path}")
    if ws.source_path and p.resolve() == Path(ws.source_path).resolve():
        raise ToolError("The reference is the dataset being analyzed; use an independent labeled dataset.")
    ref = ad_.read_h5ad(p)
    if label_key not in ref.obs:
        cats = [c for c in ref.obs.columns if ref.obs[c].dtype.name in ("category", "object")]
        raise ToolError(f"'{label_key}' not in the reference obs. Categorical columns: {cats[:15]}")
    ref = ref[ref.obs[label_key].notna()].copy()
    Xr = ref.X
    sample = Xr[: min(200, ref.n_obs)]
    sample = sample.toarray() if sp.issparse(sample) else np.asarray(sample)
    if np.allclose(sample, np.round(sample)) and sample.max() > 20:      # raw counts
        sc.pp.normalize_total(ref)
        sc.pp.log1p(ref)
    shared = q.var_names.intersection(ref.var_names)
    if len(shared) < 500:
        raise ToolError(f"Only {len(shared)} genes shared with the reference; check species and gene naming "
                        "(symbols vs Ensembl IDs).")
    ref = ref[:, shared].copy()
    sc.pp.highly_variable_genes(ref, n_top_genes=min(2000, len(shared)), flavor="seurat")
    genes = ref.var_names[ref.var.highly_variable]

    def dense(m):
        return m.toarray() if sp.issparse(m) else np.asarray(m)
    R = dense(ref[:, genes].X).astype(np.float32)
    Q = dense(_lognorm(q)[:, [q.var_names.get_loc(g) for g in genes]]).astype(np.float32)
    mu, sd = R.mean(0), R.std(0)
    sd[sd == 0] = 1
    R = np.clip((R - mu) / sd, -10, 10)
    Q = np.clip((Q - mu) / sd, -10, 10)
    n_pcs = int(min(n_pcs, R.shape[1] - 1, R.shape[0] - 1))
    _, _, Vt = np.linalg.svd(R - R.mean(0), full_matrices=False)
    W = Vt[:n_pcs].T
    nn = NearestNeighbors(n_neighbors=int(k)).fit(R @ W)
    idx = nn.kneighbors(Q @ W, return_distance=False)
    ref_lab = ref.obs[label_key].astype(str).values
    votes = ref_lab[idx]
    labs, conf = [], []
    for row in votes:
        u, c = np.unique(row, return_counts=True)
        j = c.argmax()
        labs.append(u[j])
        conf.append(c[j] / len(row))
    conf = np.array(conf)
    labs = np.where(conf >= min_confidence, labs, "Unassigned")
    q.obs["transfer_label"] = pd.Categorical(labs)
    q.obs["transfer_confidence"] = conf
    out = {"reference_cells": int(ref.n_obs), "genes_used": int(len(genes)),
           "reference_types": sorted(set(ref_lab)), "unassigned_frac": _r(float((labs == "Unassigned").mean())),
           "median_confidence": _r(float(np.median(conf)))}
    if "leiden" in q.obs:
        out["clusters"] = cluster_majority(q, "transfer_label")
    return out


@registry.register(
    "Annotate with a pretrained CellTypist model (logistic regression on log1p CP10k expression). "
    "Writes obs 'celltypist_label' and reports each cluster's majority label. Models download on first "
    "use (needs network and `pip install celltypist`). Immune_All_Low.pkl / Immune_All_High.pkl suit "
    "blood and immune cells; pick a tissue model otherwise (celltypist.models.models_description()).",
    {"model": "CellTypist model file name, e.g. 'Immune_All_Low.pkl', or a path to a .pkl",
     "majority_voting": "Smooth predictions within the current Leiden clusters (default true)"},
    modality="rna", requires=["cluster"])
def celltypist_annotate(ws: Workspace, model: str = "Immune_All_Low.pkl", majority_voting: bool = True) -> dict:
    try:
        import celltypist
        from celltypist import models
    except ImportError:
        raise ToolError("CellTypist is not installed (pip install celltypist). Use reference_marker_scores "
                        "or transfer_labels instead.")
    import scanpy as sc
    ad = ws.adata
    if "counts" not in ad.layers:
        raise ToolError("No raw counts layer; CellTypist needs log1p CP10k computed from counts.")
    tmp = sc.AnnData(ad.layers["counts"].copy(), obs=ad.obs[["leiden"]].copy(), var=pd.DataFrame(index=ad.var_names))
    sc.pp.normalize_total(tmp, target_sum=1e4)
    sc.pp.log1p(tmp)
    try:
        if not Path(model).exists():
            models.download_models(model=[model], force_update=False)
        m = models.Model.load(model)
    except Exception as e:  # noqa: BLE001
        raise ToolError(f"Could not load CellTypist model '{model}': {e}")
    pred = celltypist.annotate(tmp, model=m, majority_voting=bool(majority_voting),
                               over_clustering="leiden" if majority_voting else None)
    res = pred.predicted_labels
    col = "majority_voting" if majority_voting and "majority_voting" in res else "predicted_labels"
    ad.obs["celltypist_label"] = pd.Categorical(res[col].astype(str).reindex(ad.obs_names).values)
    if "conf_score" in pred.predicted_labels:
        ad.obs["celltypist_conf"] = pred.predicted_labels["conf_score"].reindex(ad.obs_names).values
    return {"model": model, "n_model_types": int(len(m.cell_types)), "used": col,
            "clusters": cluster_majority(ad, "celltypist_label")}


@registry.register(
    "Compare annotation sources cluster by cluster. Default columns: every one present among "
    "cell_type, transfer_label, celltypist_label, reference_top. For each cluster gives each source's "
    "majority label and a status: agree (same type up to wording, 'CD14+ Monocytes' ~ 'Monocytes'), "
    "compatible (same lineage, different detail, 'CD4 T cells' ~ 'T memory cells'), or disagree "
    "('CD8 T cells' vs 'NK cells'). Disagreeing clusters are the ones to inspect with marker_table or "
    "refine_clusters before finalizing labels.",
    {"columns": "obs columns to compare (default: the annotation columns present)"},
    modality="any", requires=["cluster"])
def compare_annotations(ws: Workspace, columns: list | None = None) -> dict:
    ad = ws.adata
    cols = columns or [c for c in ("cell_type", "transfer_label", "celltypist_label", "reference_top") if c in ad.obs]
    missing = [c for c in cols if c not in ad.obs]
    if missing:
        raise ToolError(f"Columns not in obs: {missing}")
    if len(cols) < 2:
        raise ToolError(f"Need at least two annotation columns; found {cols}. Run reference_marker_scores, "
                        "transfer_labels or celltypist_annotate first.")
    maj = {c: cluster_majority(ad, c) for c in cols}
    sizes = ad.obs["leiden"].astype(str).value_counts()
    rows, disagree = {}, []
    for cl in sorted(maj[cols[0]], key=lambda c: (len(c), c)):
        labs = {c: maj[c][cl]["label"] for c in cols}
        vals = list(labs.values())
        pairs = [(i, j) for i in range(len(vals)) for j in range(i + 1, len(vals))]
        if all(labels_agree(vals[i], vals[j]) for i, j in pairs):
            status = "agree"
        elif all(labels_compatible(vals[i], vals[j]) for i, j in pairs):
            status = "compatible"          # same lineage, sources differ in detail
        else:
            status = "disagree"
        rows[cl] = {"n_cells": int(sizes.get(cl, 0)), "labels": labs, "status": status}
        if status == "disagree":
            disagree.append(cl)
    frac = lambda st: _r(sum(r["n_cells"] for r in rows.values() if r["status"] in st) / max(ad.n_obs, 1))
    return {"columns": cols, "clusters": rows, "clusters_to_check": disagree,
            "agreeing_cell_frac": frac({"agree"}), "compatible_cell_frac": frac({"agree", "compatible"})}


@registry.register(
    "Set final cell-type labels cluster by cluster, e.g. after compare_annotations. labels_json maps "
    "EVERY cluster to a label. marker_json gives markers for each label so quality_report and the "
    "reward can check the labels; if omitted, markers are taken from the reference database for "
    "labels it knows, and labels it does not know are rejected.",
    {"labels_json": 'JSON {cluster id: label}, e.g. {"0": "CD4 T cells", "1": "B cells"}',
     "marker_json": "JSON {label: [marker genes]} (recommended)"},
    modality="any", requires=["cluster"], invariants=[inv_annotation()])
def label_clusters(ws: Workspace, labels_json: str, marker_json: str = "") -> dict:
    from .knowledge import reference_panel
    ad = ws.adata
    try:
        mapping = {str(k): str(v) for k, v in json.loads(labels_json).items()}
    except (json.JSONDecodeError, AttributeError) as e:
        raise ToolError(f"labels_json must be a JSON object {{cluster: label}}: {e}")
    clusters = set(ad.obs["leiden"].astype(str))
    missing = sorted(clusters - set(mapping), key=lambda c: (len(c), c))
    extra = sorted(set(mapping) - clusters)
    if missing or extra:
        raise ToolError(f"labels_json must cover exactly the current clusters. Missing: {missing}; unknown: {extra}")
    labels = set(mapping.values())
    if marker_json:
        try:
            panel = json.loads(marker_json)
        except json.JSONDecodeError as e:
            raise ToolError(f"marker_json is not valid JSON: {e}")
        unmapped = sorted(l for l in labels if l not in panel and not l.startswith("Unresolved"))
        if unmapped:
            raise ToolError(f"marker_json has no markers for: {unmapped}")
    else:
        panel, unmapped = reference_panel(labels, _resolve_reference(ws, ""), ad.var_names)
        if unmapped:
            raise ToolError(f"No reference markers for {unmapped}; pass marker_json with markers for them.")
    panel = {l: [g for g in gs if g in ad.var_names] for l, gs in panel.items() if l in labels}
    ad.obs["cell_type"] = ad.obs["leiden"].astype(str).map(mapping).astype("category")
    ad.uns.pop("labels_stale", None)
    ad.uns["annotate_panel"] = json.dumps(panel)
    unresolved = [c for c, l in mapping.items() if l.startswith("Unresolved")]
    out = {"calls": {c: {"cell_type": l} for c, l in mapping.items()}, "low_confidence_clusters": unresolved,
           "panel_source": "marker_json" if marker_json else "reference"}
    if ws.allowed_labels:
        allowed = set(ws.allowed_labels)
        outside = sorted(l for l in labels if l not in allowed and not l.startswith("Unresolved"))
        if outside:
            out["labels_outside_allowed"] = outside
    return out
