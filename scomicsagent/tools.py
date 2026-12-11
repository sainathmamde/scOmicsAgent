"""Allow-listed single-cell analysis tools.

Design choice: the agent can only act through these typed functions; it never
runs arbitrary code. Each tool validates its inputs, mutates a shared
`Workspace`, and returns a compact JSON-serialisable summary (never the matrix
itself) so the LLM sees results without blowing up its context window.
"""
from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, get_type_hints

import numpy as np
import pandas as pd

_PY_TO_JSON = {str: "string", int: "integer", float: "number", bool: "boolean",
               list: "array", dict: "object"}


class ToolError(Exception):
    """Raised for bad inputs or invalid workflow order; returned to the LLM as an error."""


@dataclass
class Workspace:
    """Shared state that tools read and write."""
    adata: Any = None
    out_dir: Path = Path("scomicsagent_out")
    history: list[str] = field(default_factory=list)  # completed steps, in order
    artifacts: list[str] = field(default_factory=list)  # files written
    violations: list[dict] = field(default_factory=list)  # invariant failures, for the reviewer
    source_path: str = ""  # raw input, so later rounds can always find it
    allowed_labels: list = field(default_factory=list)  # label vocabulary for this task, if any
    reference: Any = None  # reference markers: 'panglaodb', a GMT path or {cell type: genes}
    modality: str = "rna"

    def __post_init__(self):
        self.out_dir = Path(self.out_dir)

    def require(self, step: str):
        if self.adata is None:
            raise ToolError("No dataset loaded. Call load_data first.")
        if step and step not in self.history:
            raise ToolError(f"Step '{step}' must run before this tool. Completed: {self.history}")


@dataclass
class Tool:
    name: str
    description: str
    fn: Callable
    schema: dict
    modality: str = "any"            # "rna", "atac", "methylation", "multiome", "any"
    requires: tuple = ()             # tools that must have run first
    invariants: tuple = ()           # callables (ws, result) -> str | None (None = holds)

    def spec(self) -> dict:
        return {"name": self.name, "description": self.description, "input_schema": self.schema}


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, description: str, param_docs: dict[str, str] | None = None, *,
                 modality: str = "any", requires: tuple | list = (),
                 invariants: tuple | list = ()):
        """Decorator: builds the JSON schema from the signature and type hints.

        modality:   which data type the tool applies to; agents get tools filtered by modality.
        requires:   tools that must already have run (checked before the call).
        invariants: checks run after the call; each returns None if it holds or a message
                    if violated. Violations are attached to the result for the reviewer.
        """
        param_docs = param_docs or {}

        def deco(fn):
            sig = inspect.signature(fn)
            hints = get_type_hints(fn)
            props, required = {}, []
            for pname, p in sig.parameters.items():
                if pname == "ws":
                    continue
                t = hints.get(pname, str)
                origin = getattr(t, "__origin__", None)
                jtype = _PY_TO_JSON.get(origin or t, "string")
                prop = {"type": jtype}
                if jtype == "array":
                    prop["items"] = {"type": "string"}
                if pname in param_docs:
                    prop["description"] = param_docs[pname]
                if p.default is inspect.Parameter.empty:
                    required.append(pname)
                else:
                    prop["default"] = p.default
                props[pname] = prop
            schema = {"type": "object", "properties": props, "required": required}
            self._tools[fn.__name__] = Tool(fn.__name__, description, fn, schema, modality,
                                            tuple(requires), tuple(invariants))
            return fn

        return deco

    def specs(self, names: list[str] | None = None) -> list[dict]:
        return [t.spec() for n, t in self._tools.items() if names is None or n in names]

    def names(self, modality: str | None = None) -> list[str]:
        return [n for n, t in self._tools.items()
                if modality is None or t.modality in (modality, "any")]

    def get(self, name: str) -> Tool:
        return self._tools[name]

    def call(self, name: str, args: dict, ws: Workspace) -> dict:
        if name not in self._tools:
            raise ToolError(f"Unknown tool '{name}'. Available: {self.names()}")
        tool = self._tools[name]
        allowed = set(tool.schema["properties"])
        extra = set(args) - allowed
        if extra:
            raise ToolError(f"Unexpected arguments {sorted(extra)} for {name}. Allowed: {sorted(allowed)}")
        missing = [r for r in tool.schema["required"] if r not in args]
        if missing:
            raise ToolError(f"Missing required arguments {missing} for {name}")
        if tool.requires and ws.adata is None:
            raise ToolError("No dataset loaded. Call load_data first.")
        for req in tool.requires:
            if req not in ws.history:
                raise ToolError(f"'{req}' must run before {name}. Completed: {ws.history}")
        result = tool.fn(ws, **args)
        if name not in ws.history:
            ws.history.append(name)
        violations = [m for m in (inv(ws, result) for inv in tool.invariants) if m]
        if violations:
            result["invariant_violations"] = violations
            ws.violations.append({"tool": name, "violations": violations})
        json.dumps(result)  # fail loudly if a tool returns something non-serialisable
        return result


registry = ToolRegistry()

# Small built-in marker panel so annotation works offline; users can pass their own.
DEFAULT_MARKERS = {
    "T cell": ["CD3D", "CD3E", "IL7R", "TRAC"],
    "CD8 T cell": ["CD8A", "CD8B", "GZMK"],
    "NK cell": ["NKG7", "GNLY", "KLRD1"],
    "B cell": ["MS4A1", "CD79A", "CD79B"],
    "Monocyte": ["CD14", "LYZ", "S100A8", "FCGR3A"],
    "Dendritic cell": ["FCER1A", "CST3", "CLEC10A"],
    "Platelet": ["PPBP", "PF4"],
    "Hepatocyte": ["Alb", "Apoa1", "Cyp2e1", "Cyp2f2", "ALB", "APOA1"],
    "Kupffer cell": ["Clec4f", "Vsig4", "Cd5l", "CD163", "MARCO"],
    "Endothelial": ["Pecam1", "Kdr", "PECAM1", "VWF"],
    "Hepatic stellate": ["Dcn", "Reln", "Lrat", "DCN", "COL1A1"],
}


def _r(x, n=3):
    return float(round(float(x), n))


# --------------------------------------------------------------------------- invariants
# Each returns None when the property holds, or a message the reviewer will see.

def inv_retention(min_frac: float = 0.5):
    def check(ws, r):
        if r.get("frac_kept", 1) < min_frac:
            return f"QC removed {1 - r['frac_kept']:.0%} of cells (more than {1 - min_frac:.0%}); thresholds may be too strict"
    check.__name__ = f"retention>={min_frac}"
    return check


def inv_finite_nonneg(ws, r):
    X = ws.adata.X
    data = X.data if hasattr(X, "data") else np.asarray(X)
    if not np.isfinite(data).all():
        return "Normalized matrix contains NaN/inf"
    if (data < 0).any():
        return "Normalized matrix has negative values before scaling"


def inv_embedding(ws, r):
    for k in ("X_pca", "X_umap"):
        if k not in ws.adata.obsm:
            return f"{k} missing after embed"
        if not np.isfinite(ws.adata.obsm[k]).all():
            return f"{k} contains NaN/inf"


def inv_clusters(min_frac: float = 0.005, max_clusters: int = 60):
    def check(ws, r):
        msgs = []
        if r["n_clusters"] < 2:
            msgs.append("Only one cluster")
        if r["n_clusters"] > max_clusters:
            msgs.append(f"{r['n_clusters']} clusters (> {max_clusters}); likely over-split")
        if r["smallest_cluster_frac"] < min_frac:
            msgs.append(f"Smallest cluster is {r['smallest_cluster_frac']:.2%} of cells (< {min_frac:.1%})")
        if r.get("silhouette") is not None and r["silhouette"] < 0:
            msgs.append(f"Negative silhouette ({r['silhouette']}); clusters overlap in PCA space")
        return "; ".join(msgs) or None
    return check


def inv_annotation(max_unresolved_frac: float = 0.25):
    def check(ws, r):
        msgs = []
        n = len(r["calls"])
        k = len(r["low_confidence_clusters"])
        if n and k / n > max_unresolved_frac:
            msgs.append(f"{k}/{n} clusters have low-confidence annotations")
        if r.get("labels_outside_allowed"):
            msgs.append(f"labels not in the allowed list: {r['labels_outside_allowed']} "
                        "(rename to the closest allowed label or 'Unresolved')")
        return "; ".join(msgs) or None
    return check


def graph_mixing(ad, batch_key: str, n_sample: int = 5000) -> float:
    """Batch mixing on the kNN graph that clustering uses (obsp['distances']): mean normalized
    entropy of batch labels among each cell's graph neighbours. 1 = as mixed as the batch
    composition allows, 0 = neighbourhoods are single-batch. Same measure for every method."""
    D = ad.obsp["distances"].tocsr()
    b = ad.obs[batch_key].astype(str).values
    cats, codes = np.unique(b, return_inverse=True)
    if len(cats) < 2:
        return 1.0
    p_g = np.bincount(codes, minlength=len(cats)) / len(codes)
    h_max = -(p_g[p_g > 0] * np.log(p_g[p_g > 0])).sum()
    rng = np.random.default_rng(0)
    idx = rng.choice(ad.n_obs, min(n_sample, ad.n_obs), replace=False)
    ent = []
    for i in idx:
        nb = D.indices[D.indptr[i]:D.indptr[i + 1]]
        if len(nb) == 0:
            continue
        p = np.bincount(codes[nb], minlength=len(cats)) / len(nb)
        p = p[p > 0]
        ent.append(-(p * np.log(p)).sum())
    # Normalizing by the global composition can exceed 1 when donors are unequal; cap it.
    return float(min(1.0, np.mean(ent) / h_max)) if ent and h_max > 0 else 0.0


def mnn_correct(X: np.ndarray, batches: np.ndarray, k: int = 20, smooth_k: int = 50) -> tuple[np.ndarray, dict]:
    """fastMNN-style correction in PCA space.

    Batches are merged largest-first. For each new batch, mutual nearest neighbour pairs with
    the merged reference are found (cosine-normalized space); each pair gives a correction
    vector (ref - query). Every query cell is shifted by a Gaussian-weighted average of the
    vectors of its nearest MNN cells, so the correction varies smoothly across cell types.
    """
    from sklearn.neighbors import NearestNeighbors
    Xc = X.astype(np.float64).copy()
    cos = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-12)
    order = list(pd.Series(batches).value_counts().index)
    ref_idx = np.where(batches == order[0])[0]
    pairs_per_batch = {}
    for bname in order[1:]:
        q_idx = np.where(batches == bname)[0]
        R, Q = Xc[ref_idx], Xc[q_idx]
        kk = int(min(k, len(ref_idx) - 1, len(q_idx) - 1))
        if kk < 1:
            pairs_per_batch[str(bname)] = 0
            ref_idx = np.concatenate([ref_idx, q_idx])
            continue
        nn_r = NearestNeighbors(n_neighbors=kk).fit(cos(R))
        nn_q = NearestNeighbors(n_neighbors=kk).fit(cos(Q))
        q2r = nn_r.kneighbors(cos(Q), return_distance=False)
        r2q = nn_q.kneighbors(cos(R), return_distance=False)
        r2q_sets = [set(row) for row in r2q]
        qi, ri = [], []
        for i, row in enumerate(q2r):
            for j in row:
                if i in r2q_sets[j]:
                    qi.append(i)
                    ri.append(j)
        pairs_per_batch[str(bname)] = len(qi)
        if not qi:
            ref_idx = np.concatenate([ref_idx, q_idx])
            continue
        qi, ri = np.array(qi), np.array(ri)
        vec = R[ri] - Q[qi]
        # average vectors per query MNN cell
        uq, inv = np.unique(qi, return_inverse=True)
        v_mean = np.zeros((len(uq), X.shape[1]))
        np.add.at(v_mean, inv, vec)
        v_mean /= np.bincount(inv)[:, None]
        sk = int(min(smooth_k, len(uq)))
        nn_m = NearestNeighbors(n_neighbors=sk).fit(Q[uq])
        dist, nb = nn_m.kneighbors(Q)
        bw = np.median(dist[:, -1]) + 1e-12
        w = np.exp(-(dist ** 2) / (2 * bw ** 2))
        w /= w.sum(1, keepdims=True)
        Xc[q_idx] = Q + np.einsum("ij,ijk->ik", w, v_mean[nb])
        ref_idx = np.concatenate([ref_idx, q_idx])
    return Xc.astype(np.float32), pairs_per_batch


def inv_mixing_improved(ws, r):
    if r.get("mixing_after") is None or r.get("method") == "bbknn":
        return None
    if r["mixing_after"] < r["mixing_before"]:
        return f"Batch mixing got worse after {r['method']} ({r['mixing_before']} -> {r['mixing_after']})"
    if r["mixing_after"] < 0.3:
        return (f"Batches still largely separated after {r['method']} (mixing {r['mixing_after']}); "
                "try another method or check that the batch column is right")


# --------------------------------------------------------------------------- quality scorecard

QUALITY_THRESHOLDS = {  # calibrated with benchmarks/calibrate_reviewer.py on 27 runs (Dec 1, 2026)
    "min_retention": 0.5,               # blocking below this
    "min_marker_supported_frac": 0.90,  # share of cells whose label is backed by its markers
                                        # (rho = +0.88 with accuracy; 0.90 gave the best separation)
    "max_unresolved_frac": 0.10,        # share of cells left 'Unresolved'
}


def marker_support(adata, panel: dict, min_frac: float = 0.2, min_enrichment: float = 1.5) -> dict:
    """Per-cluster check: are the assigned type's markers detected and enriched, and does no
    other type fit better? Returns per-cluster verdicts and the share of cells supported."""
    import scipy.sparse as sp
    X = adata.layers["lognorm"] if "lognorm" in adata.layers else adata.X
    lab = adata.obs["leiden"].astype(str).values
    ct = adata.obs["cell_type"].astype(str).values
    genes = sorted({g for gs in panel.values() for g in gs if g in adata.var_names})
    if not genes:
        return {"supported_frac": 0.0, "clusters": {}}
    D = X[:, [adata.var_names.get_loc(g) for g in genes]]
    D = (D > 0).toarray() if sp.issparse(D) else (np.asarray(D) > 0)
    gi = {g: i for i, g in enumerate(genes)}
    res, supported_cells = {}, 0
    for cl in np.unique(lab):
        m = lab == cl
        f_in, f_out = D[m].mean(0), (D[~m].mean(0) if (~m).any() else np.zeros(len(genes)))
        def frac_present(gs):
            idx = [gi[g] for g in gs if g in gi]
            if not idx:
                return 0.0
            ok = [(f_in[i] >= min_frac) and (f_in[i] >= min_enrichment * max(f_out[i], 1e-3)) for i in idx]
            return float(np.mean(ok))
        a = ct[m][0]
        score = {t: frac_present(gs) for t, gs in panel.items()}
        own = score.get(a, 0.0)
        best = max(score, key=score.get) if score else None
        # supported = the assigned type fits at least as well as any other type, with at least one
        # of its markers clearly present (relative, so a few weak markers in a panel don't matter)
        ok = (a in panel) and own > 0 and own >= max(score.values())
        res[cl] = {"label": a, "own_markers_present": round(own, 2), "best_by_markers": best, "supported": ok}
        supported_cells += int(m.sum()) if ok else 0
    return {"supported_frac": supported_cells / len(lab), "clusters": res}


def quality_scorecard(adata, panel: dict | None, allowed: list | None, retention: float | None,
                      open_violations: list | None = None, thresholds: dict | None = None) -> dict:
    """Evidence-based run quality. Blocking issues mean the result should not be approved;
    advisory issues are worth fixing but don't make the labels wrong."""
    th = {**QUALITY_THRESHOLDS, **(thresholds or {})}
    blocking, advisory, metrics = [], [], {}
    if "cell_type" not in adata.obs:
        return {"metrics": {}, "blocking": ["no cell_type labels: run annotate"], "advisory": [],
                "recommended_verdict": "revise"}
    ct = adata.obs["cell_type"].astype(str)
    unres = float(ct.str.startswith("Unresolved").mean())
    metrics["unresolved_frac"] = round(unres, 3)
    if unres > th["max_unresolved_frac"]:
        blocking.append(f"{unres:.0%} of cells are Unresolved (max {th['max_unresolved_frac']:.0%}); "
                        "refine those clusters or extend the panel")
    if adata.uns.get("labels_stale"):
        blocking.append("labels predate the last refine_clusters; run annotate again")
    if allowed:
        outside = sorted(set(ct) - set(allowed) - {"Unresolved"} - {x for x in set(ct) if x.startswith("Unresolved")})
        if outside:
            blocking.append(f"labels outside the allowed list: {outside}")
        metrics["allowed_labels_used"] = f"{len(set(ct) & set(allowed))}/{len(allowed)}"
    if retention is not None:
        metrics["retention"] = round(retention, 3)
        if retention < th["min_retention"]:
            blocking.append(f"QC kept only {retention:.0%} of cells")
    if panel:
        ms = marker_support(adata, panel)
        metrics["marker_supported_frac"] = round(ms["supported_frac"], 3)
        unsupported = {c: v for c, v in ms["clusters"].items() if not v["supported"]}
        metrics["unsupported_clusters"] = {c: f"{v['label']} (own markers {v['own_markers_present']:.0%}, "
                                              f"best fit {v['best_by_markers']})" for c, v in unsupported.items()}
        if ms["supported_frac"] < th["min_marker_supported_frac"]:
            blocking.append(f"only {ms['supported_frac']:.0%} of cells have labels backed by their markers "
                            f"(min {th['min_marker_supported_frac']:.0%}); fix the clusters listed in "
                            "unsupported_clusters")
        elif unsupported:
            advisory.append(f"{len(unsupported)} small cluster(s) lack marker support: {list(unsupported)}")
    else:
        blocking.append("no marker panel recorded: run annotate with marker_json")
    if "leiden" in adata.obs:
        sizes = adata.obs["leiden"].value_counts()
        metrics["n_clusters"] = int(len(sizes))
    for v in open_violations or []:
        advisory.append(f"{v['tool']}: {'; '.join(v['violations'])}")
    return {"metrics": metrics, "blocking": blocking, "advisory": advisory,
            "recommended_verdict": "approve" if not blocking else "revise",
            "thresholds": th}


# --------------------------------------------------------------------------- tools

@registry.register(
    "Load a single-cell dataset (.h5ad, 10x .h5, or 10x mtx directory). Must be called first.",
    {"path": "Path to the raw-count dataset", "fmt": "One of 'auto', 'h5ad', '10x_h5', '10x_mtx'",
     "reload": "Set true only to discard all progress and start over from raw data"},
    modality="any", requires=[], invariants=[])
def load_data(ws: Workspace, path: str, fmt: str = "auto", reload: bool = False) -> dict:
    import scanpy as sc
    import scipy.sparse as sp
    if ws.adata is not None and not reload:
        raise ToolError(
            f"A dataset is already loaded from {ws.source_path} and processed through {ws.history}. "
            "Loading again would reset all steps. Continue from the current state instead "
            "(re-run cluster/annotate as needed). Pass reload=true only to start over from raw data.")
    p = Path(path)
    if not p.exists():
        raise ToolError(f"Path not found: {path}")
    if fmt == "auto":
        fmt = "h5ad" if p.suffix == ".h5ad" else "10x_h5" if p.suffix == ".h5" else "10x_mtx"
    if fmt == "h5ad":
        ad = sc.read_h5ad(p)
    elif fmt == "10x_h5":
        ad = sc.read_10x_h5(p)
    elif fmt == "10x_mtx":
        ad = sc.read_10x_mtx(p)
    else:
        raise ToolError(f"Unsupported fmt '{fmt}'")
    sample = ad.X[: min(500, ad.n_obs)]
    vals = sample.data if sp.issparse(sample) else np.asarray(sample).ravel()
    if vals.size and ((vals < 0).any() or not np.allclose(vals, np.round(vals))):
        raise ToolError(
            f"{path} does not contain raw counts (found negative or non-integer values). "
            f"Load the raw-count file instead{' (' + ws.source_path + ')' if ws.source_path else ''}.")
    ad.var_names_make_unique()
    ad.layers["counts"] = ad.X.copy()
    ad.uns["n_cells_loaded"] = int(ad.n_obs)
    ws.adata = ad
    ws.history = ["load_data"]
    ws.source_path = str(p)
    batchy = {c: int(ad.obs[c].nunique()) for c in ad.obs.columns
              if 1 < ad.obs[c].nunique() <= max(2, ad.n_obs // 50)}
    return {"n_cells": int(ad.n_obs), "n_genes": int(ad.n_vars),
            "obs_columns": list(ad.obs.columns)[:30], "possible_batch_columns": batchy,
            "example_genes": list(ad.var_names[:10])}


@registry.register(
    "Compute QC metrics (counts, genes, mitochondrial %) and return their distribution. "
    "Use this to choose filtering thresholds.",
    {"mito_prefix": "Prefix of mitochondrial genes, e.g. 'MT-' (human) or 'mt-' (mouse)"},
    modality="rna", requires=['load_data'], invariants=[])
def qc_summary(ws: Workspace, mito_prefix: str = "MT-") -> dict:
    import scanpy as sc
    ws.require("load_data")
    ad = ws.adata
    ad.var["mt"] = ad.var_names.str.startswith(mito_prefix)
    sc.pp.calculate_qc_metrics(ad, qc_vars=["mt"], inplace=True, percent_top=(20,), log1p=True)
    q = [0.01, 0.05, 0.5, 0.95, 0.99]
    desc = lambda col: {f"q{int(k*100)}": _r(v, 1) for k, v in ad.obs[col].quantile(q).items()}
    return {"n_cells": int(ad.n_obs), "n_mito_genes": int(ad.var["mt"].sum()),
            "total_counts": desc("total_counts"), "n_genes_by_counts": desc("n_genes_by_counts"),
            "pct_counts_mt": desc("pct_counts_mt"),
            "pct_counts_in_top_20_genes": desc("pct_counts_in_top_20_genes")}


@registry.register(
    "Filter cells and genes by QC thresholds. Returns how many cells were removed by each rule.",
    {"min_genes": "Minimum genes detected per cell", "max_genes": "Maximum genes per cell (doublet guard)",
     "max_pct_mt": "Maximum mitochondrial percent", "min_cells": "Keep genes detected in at least this many cells"},
    modality="rna", requires=['qc_summary'], invariants=[inv_retention(0.5)])
def filter_cells(ws: Workspace, min_genes: int = 200, max_genes: int = 6000,
                 max_pct_mt: float = 20.0, min_cells: int = 3) -> dict:
    import scanpy as sc
    ws.require("qc_summary")
    ad = ws.adata
    n0 = ad.n_obs
    obs = ad.obs
    removed = {"low_genes": int((obs.n_genes_by_counts < min_genes).sum()),
               "high_genes": int((obs.n_genes_by_counts > max_genes).sum()),
               "high_mt": int((obs.pct_counts_mt > max_pct_mt).sum())}
    keep = ((obs.n_genes_by_counts >= min_genes) & (obs.n_genes_by_counts <= max_genes)
            & (obs.pct_counts_mt <= max_pct_mt))
    if keep.sum() < 50:
        raise ToolError(f"Thresholds would leave only {int(keep.sum())} cells; loosen them.")
    ws.adata = ad[keep.values].copy()
    g0 = ws.adata.n_vars
    sc.pp.filter_genes(ws.adata, min_cells=min_cells)
    return {"cells_before": int(n0), "cells_after": int(ws.adata.n_obs),
            "frac_kept": _r(ws.adata.n_obs / n0), "removed_by_rule": removed,
            "genes_before": int(g0), "genes_after": int(ws.adata.n_vars)}


@registry.register(
    "Best-practice QC (sc-best-practices): flag cells more than n_mads median absolute deviations "
    "from the median on log total counts, log genes detected and top-20-gene fraction (both sides), "
    "and remove high-mito cells only if above BOTH median + mt_mads MADs AND mt_max_pct. Computed per "
    "batch when batch_key is given. Then keeps genes detected in at least min_cells cells. "
    "Use instead of filter_cells unless you have a reason for fixed thresholds.",
    {"n_mads": "MADs for counts/genes/top-20 fraction (default 5, lenient)",
     "mt_mads": "MADs above the median for mito fraction (default 3)",
     "mt_max_pct": "Fixed mito cutoff that must also be exceeded (default 8)",
     "batch_key": "obs column to compute thresholds within each sample (optional)",
     "min_cells": "Keep genes detected in at least this many cells (default 20)"},
    modality="rna", requires=["qc_summary"], invariants=[inv_retention(0.5)])
def qc_filter_mad(ws: Workspace, n_mads: float = 5.0, mt_mads: float = 3.0, mt_max_pct: float = 8.0,
                  batch_key: str = "", min_cells: int = 20) -> dict:
    import scanpy as sc
    ad = ws.adata
    if batch_key and batch_key not in ad.obs:
        raise ToolError(f"'{batch_key}' not in obs")
    groups = ad.obs[batch_key].astype(str) if batch_key else pd.Series("all", index=ad.obs_names)

    def mad_out(x, n, side="both"):
        med = np.median(x)
        mad = np.median(np.abs(x - med)) * 1.4826
        if mad == 0:
            return np.zeros(len(x), bool)
        hi = x > med + n * mad
        return hi if side == "high" else (hi | (x < med - n * mad))

    obs = ad.obs
    flags = {k: np.zeros(ad.n_obs, bool) for k in ("counts", "genes", "top20", "mito")}
    per_batch = {}
    for g, idx in groups.groupby(groups).groups.items():
        m = obs.index.isin(idx)
        o = obs[m]
        f_c = mad_out(o["log1p_total_counts"].values, n_mads)
        f_g = mad_out(o["log1p_n_genes_by_counts"].values, n_mads)
        f_t = mad_out(o["pct_counts_in_top_20_genes"].values, n_mads)
        f_m = mad_out(o["pct_counts_mt"].values, mt_mads, "high") & (o["pct_counts_mt"].values > mt_max_pct)
        for k, f in zip(("counts", "genes", "top20", "mito"), (f_c, f_g, f_t, f_m)):
            flags[k][m] = f
        per_batch[g] = {"cells": int(m.sum()), "removed": int((f_c | f_g | f_t | f_m).sum())}
    bad = flags["counts"] | flags["genes"] | flags["top20"] | flags["mito"]
    n0 = ad.n_obs
    if (~bad).sum() < 50:
        raise ToolError("MAD filtering would leave fewer than 50 cells; check the data.")
    ws.adata = ad[~bad].copy()
    g0 = ws.adata.n_vars
    sc.pp.filter_genes(ws.adata, min_cells=min_cells)
    if "filter_cells" not in ws.history:
        ws.history.append("filter_cells")  # downstream steps treat this as the filtering step
    out = {"cells_before": int(n0), "cells_after": int(ws.adata.n_obs), "frac_kept": _r(ws.adata.n_obs / n0),
           "removed_by_rule": {k: int(v.sum()) for k, v in flags.items()},
           "genes_before": int(g0), "genes_after": int(ws.adata.n_vars)}
    if batch_key:
        out["per_batch"] = per_batch
    return out


def doublet_calls(ad, batch_key: str = "", method: str = "consensus", doublet_rate: float = 0) -> dict:
    """Score and call doublets per sample on raw counts; returns arrays and per-sample info."""
    import os
    import anndata as ad_module
    import scanpy as sc
    from scipy.stats import rankdata
    from .doublets import call_top, doubletfinder_scores, expected_doublet_rate, homotypic_fraction
    sc.settings.n_jobs = min(max(sc.settings.n_jobs, 1), os.cpu_count() or 1)
    counts = sp_csr(ad.layers["counts"] if "counts" in ad.layers else ad.X)
    groups = ad.obs[batch_key].astype(str).values if batch_key else np.array(["all"] * ad.n_obs)
    score = np.zeros(ad.n_obs)
    s_scr = np.full(ad.n_obs, np.nan)
    s_df = np.full(ad.n_obs, np.nan)
    pred = np.zeros(ad.n_obs, dtype=bool)
    per = {}
    for g in pd.unique(groups):
        idx = np.where(groups == g)[0]
        n = len(idx)
        if n < 50:
            per[str(g)] = {"n_cells": n, "skipped": "fewer than 50 cells"}
            continue
        parts = []
        info = {"n_cells": n}
        if method in ("consensus", "scrublet"):
            tmp = ad_module.AnnData(counts[idx].copy())
            sc.pp.scrublet(tmp, random_state=0, verbose=False)
            s_scr[idx] = tmp.obs["doublet_score"].values
            parts.append(s_scr[idx])
        if method in ("consensus", "doubletfinder"):
            r = doubletfinder_scores(counts[idx])
            s_df[idx] = r["pANN"]
            info["doubletfinder_pK"] = r["pK"]
            parts.append(s_df[idx])
        sc_g = parts[0] if len(parts) == 1 else np.mean([rankdata(p) / n for p in parts], axis=0)
        rate = doublet_rate or expected_doublet_rate(n)
        homo = homotypic_fraction(ad.obs["leiden"].values[idx]) if "leiden" in ad.obs else 0.0
        n_call = int(round(rate * n * (1 - homo)))
        pred[idx] = call_top(sc_g, n_call)
        score[idx] = rankdata(sc_g) / n if method == "consensus" else sc_g
        info |= {"expected_rate": _r(rate), "homotypic_share": _r(homo), "called": int(pred[idx].sum())}
        per[str(g)] = info
    return {"score": score, "scrublet": s_scr, "pANN": s_df, "pred": pred, "per": per}


@registry.register(
    "Detect doublets on raw counts, per sample when batch_key is given (doublets only form within a "
    "capture). method: 'consensus' (default; averages the ranks of DoubletFinder and Scrublet, which "
    "catch different doublets), 'doubletfinder' (artificial-neighbor fraction, McGinnis et al. 2019, "
    "our Python reimplementation) or 'scrublet'. In each sample the top expected-rate share of cells "
    "is called (10x rule: ~0.8% per 1,000 cells, minus homotypic doublets when clusters exist), because "
    "Scrublet's automatic threshold often calls almost nothing. Adds obs 'doublet_score' (0-1) and "
    "'predicted_doublet'. Flags only; remove with remove_doublets. Run after QC, before normalize_hvg.",
    {"batch_key": "obs column identifying samples/captures (strongly recommended if present)",
     "method": "'consensus' (default), 'doubletfinder' or 'scrublet'",
     "doublet_rate": "Expected doublet fraction per sample; 0 = 10x rule from the cell count",
     "remove": "Drop predicted doublets now (default false; or call remove_doublets later)"},
    modality="rna", requires=["filter_cells"])
def detect_doublets(ws: Workspace, batch_key: str = "", method: str = "consensus", doublet_rate: float = 0,
                    remove: bool = False) -> dict:
    ad = ws.adata
    method = method.lower()
    if method not in ("consensus", "doubletfinder", "scrublet"):
        raise ToolError("method must be 'consensus', 'doubletfinder' or 'scrublet'")
    if "normalize_hvg" in ws.history:
        raise ToolError("Run detect_doublets before normalize_hvg (it needs raw counts and should run "
                        "before cells are normalized together).")
    if batch_key and batch_key not in ad.obs:
        raise ToolError(f"'{batch_key}' not in obs")
    c = doublet_calls(ad, batch_key, method, doublet_rate)
    score, s_scr, s_df, pred, per = c["score"], c["scrublet"], c["pANN"], c["pred"], c["per"]
    ad.obs["doublet_score"] = score
    ad.obs["predicted_doublet"] = pred
    if method in ("consensus", "scrublet"):
        ad.obs["doublet_score_scrublet"] = s_scr
    if method in ("consensus", "doubletfinder"):
        ad.obs["doublet_pANN"] = s_df
    n_dbl = int(pred.sum())
    out = {"method": method, "n_doublets": n_dbl, "doublet_rate": _r(n_dbl / ad.n_obs)}
    if batch_key:
        out["rate_per_batch"] = {str(k): _r(v) for k, v in
                                 ad.obs.groupby(batch_key, observed=True)["predicted_doublet"].mean().items()}
        out["per_sample"] = per
    elif per:
        out |= {k: v for k, v in next(iter(per.values())).items() if k != "n_cells"}
    if remove:
        out["removed"] = _drop_doublets(ws)
    return out


def sp_csr(X):
    import scipy.sparse as sp
    return sp.csr_matrix(X)


def _drop_doublets(ws: Workspace, clusters: list | None = None) -> int:
    """Remove predicted doublets (and whole clusters if given). Anything computed after QC is
    recomputed: steps from normalize_hvg on are cleared from the history."""
    ad = ws.adata
    drop = ad.obs["predicted_doublet"].values.astype(bool) if "predicted_doublet" in ad.obs else np.zeros(ad.n_obs, bool)
    if clusters:
        drop |= ad.obs["leiden"].astype(str).isin([str(c) for c in clusters]).values
    n = int(drop.sum())
    if n:
        ws.adata = ad[~drop].copy()
        later = {"normalize_hvg", "embed", "integrate", "cluster", "refine_clusters", "annotate", "label_clusters",
                 "find_markers", "marker_table", "cluster_scan", "rare_cluster_check", "reference_marker_scores",
                 "transfer_labels", "celltypist_annotate", "compare_annotations", "plot_umap"}
        if later & set(ws.history):
            ws.history = [h for h in ws.history if h not in later]
            if "counts" in ws.adata.layers:
                ws.adata.X = ws.adata.layers["counts"].copy()
            for k in ("leiden", "cell_type"):
                if k in ws.adata.obs:
                    del ws.adata.obs[k]
    return n


@registry.register(
    "Remove predicted doublets (from detect_doublets) and, optionally, whole clusters judged to be "
    "doublets (e.g. by rare_cluster_check). If normalization or clustering already ran, they are "
    "cleared and must be rerun on the cleaned cells.",
    {"clusters": "Cluster ids to drop entirely (optional)"},
    modality="rna", requires=["detect_doublets"])
def remove_doublets(ws: Workspace, clusters: list | None = None) -> dict:
    before = ws.adata.n_obs
    n = _drop_doublets(ws, clusters)
    return {"removed": n, "cells_before": before, "cells_after": ws.adata.n_obs,
            "must_rerun": [] if "normalize_hvg" in ws.history else
            ["normalize_hvg", "embed", "cluster"] if n else []}


def deviance_scores(counts, batches: np.ndarray | None = None) -> np.ndarray:
    """Binomial deviance per gene on raw counts (Germain et al. 2020, scry). Summed over batches
    when given, so batch differences alone don't make a gene look deviant."""
    import scipy.sparse as sp
    X = sp.csr_matrix(counts, dtype=np.float64)
    groups = [np.arange(X.shape[0])] if batches is None else [np.where(batches == b)[0] for b in np.unique(batches)]
    dev = np.zeros(X.shape[1])
    for idx in groups:
        Xb = X[idx]
        n = np.asarray(Xb.sum(1)).ravel()                 # counts per cell
        p = np.asarray(Xb.sum(0)).ravel() / max(n.sum(), 1)  # gene proportion
        # term for y = 0 entries: 2 * n_i * log(1 / (1 - p_j)) summed over all cells, corrected below
        logq = np.log1p(-np.clip(p, 0, 1 - 1e-12))
        dev += -2 * n.sum() * logq
        Xc = Xb.tocoo()
        y = Xc.data
        ni = n[Xc.row]
        pj = p[Xc.col]
        mu = ni * pj
        t1 = y * np.log(y / mu)
        nmy = ni - y
        t2 = np.where(nmy > 0, nmy * np.log(np.where(nmy > 0, nmy, 1) / (ni - mu)), 0.0)
        contrib = 2 * (t1 + t2) - (-2 * ni * logq[Xc.col])  # replace the y=0 term with the actual term
        np.add.at(dev, Xc.col, contrib)
    return dev


@registry.register(
    "Normalize (shifted log; by default to the median count depth) and select informative genes. "
    "gene_selection: 'deviance' (binomial deviance on raw counts; sc-best-practices default), "
    "'pearson_residuals' (good for rare cell types), or 'seurat' (classic dispersion-based HVGs). "
    "Pass batch_key to select genes within batches.",
    {"target_sum": "Counts per cell after normalization; 0 = median count depth (recommended)",
     "n_top_genes": "Number of genes to keep (default 4000 for deviance, 2000 otherwise if 0)",
     "gene_selection": "deviance | pearson_residuals | seurat",
     "batch_key": "obs column for batch-aware gene selection (optional)"},
    modality="rna", requires=["load_data"], invariants=[inv_finite_nonneg])
def normalize_hvg(ws: Workspace, target_sum: float = 0, n_top_genes: int = 0,
                  gene_selection: str = "deviance", batch_key: str = "") -> dict:
    import scanpy as sc
    ad = ws.adata
    gene_selection = gene_selection.lower()
    if gene_selection not in ("deviance", "pearson_residuals", "seurat"):
        raise ToolError("gene_selection must be deviance, pearson_residuals or seurat")
    if batch_key and batch_key not in ad.obs:
        raise ToolError(f"'{batch_key}' not in obs")
    n_top = n_top_genes or (4000 if gene_selection == "deviance" else 2000)
    n_top = int(min(n_top, ad.n_vars))
    ad.X = ad.layers["counts"].copy()
    if gene_selection == "deviance":
        dev = deviance_scores(ad.layers["counts"], ad.obs[batch_key].astype(str).values if batch_key else None)
        ad.var["deviance"] = dev
        top = np.argsort(-dev)[:n_top]
        ad.var["highly_variable"] = False
        ad.var.iloc[top, ad.var.columns.get_loc("highly_variable")] = True
        ranked = list(ad.var_names[top[:15]])
    elif gene_selection == "pearson_residuals":
        sc.experimental.pp.highly_variable_genes(ad, flavor="pearson_residuals", n_top_genes=n_top,
                                                 batch_key=batch_key or None)
        ranked = list(ad.var.sort_values("highly_variable_rank").index[:15])
    sc.pp.normalize_total(ad, target_sum=target_sum or None)
    sc.pp.log1p(ad)
    ad.layers["lognorm"] = ad.X.copy()
    if gene_selection == "seurat":
        sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="seurat", batch_key=batch_key or None)
        ranked = list(ad.var.sort_values("dispersions_norm", ascending=False).index[:15])
    med = float(np.median(np.asarray(ad.layers["counts"].sum(1)).ravel()))
    return {"n_selected_genes": int(ad.var.highly_variable.sum()), "gene_selection": gene_selection,
            "target_sum": target_sum or round(med), "top_genes": ranked}


@registry.register(
    "Run PCA on HVGs, build the kNN graph, and compute UMAP. Returns variance explained.",
    {"n_pcs": "Number of principal components to use", "n_neighbors": "kNN graph neighbours"},
    modality="rna", requires=['normalize_hvg'], invariants=[inv_embedding])
def embed(ws: Workspace, n_pcs: int = 30, n_neighbors: int = 15) -> dict:
    import scanpy as sc
    ad = ws.adata
    n_pcs = int(min(n_pcs, ad.var.highly_variable.sum() - 1, ad.n_obs - 1))
    # Scale a copy of the HVGs only. X keeps log-normalized values for markers and scoring.
    tmp = ad[:, ad.var.highly_variable].copy()
    tmp.X = tmp.X.toarray() if hasattr(tmp.X, "toarray") else tmp.X
    sc.pp.scale(tmp, max_value=10)
    sc.tl.pca(tmp, n_comps=n_pcs)
    ad.obsm["X_pca"] = tmp.obsm["X_pca"]
    ad.uns["pca"] = tmp.uns["pca"]
    for k in [k for k in ad.obsm if k.startswith("X_pca_") or k == "X_scanorama"]:
        del ad.obsm[k]  # a fresh embedding invalidates any earlier batch correction
    ad.uns.pop("integration", None)
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=n_pcs, use_rep="X_pca")
    sc.tl.umap(ad, random_state=0)
    vr = ad.uns["pca"]["variance_ratio"]
    return {"n_pcs": n_pcs, "var_explained_first5": [_r(v) for v in vr[:5]],
            "cum_var_explained": _r(vr.sum())}


INTEGRATION_METHODS = ("harmony", "mnn", "combat", "scanorama", "bbknn")


@registry.register(
    "Correct batch/donor effects, then rebuild the kNN graph and UMAP. Run after embed and before "
    "cluster when cells come from several donors, samples or batches. Methods: 'harmony' (corrects "
    "PCA; default), 'mnn' (mutual-nearest-neighbour correction in PCA; good when batches barely "
    "overlap), 'combat' (corrects gene expression, then redoes PCA; for mild, uniform shifts), "
    "'scanorama' (MNN-based stitching), 'bbknn' (batch-balanced neighbour graph, no corrected "
    "embedding). Reports batch mixing on the clustering graph before and after (0 = separated, "
    "1 = fully mixed), so methods can be compared.",
    {"batch_key": "obs column identifying the batch (e.g. 'donor_id', 'sample_id')",
     "method": "One of harmony, mnn, combat, scanorama, bbknn",
     "theta": "Harmony diversity penalty (default 2)",
     "n_neighbors": "kNN graph neighbours for the rebuilt graph"},
    modality="any", requires=["embed"], invariants=[inv_mixing_improved])
def integrate(ws: Workspace, batch_key: str, method: str = "harmony", theta: float = 2.0,
              n_neighbors: int = 15) -> dict:
    import anndata as ad_module
    import scanpy as sc
    ad = ws.adata
    method = method.lower().strip()
    if method not in INTEGRATION_METHODS:
        raise ToolError(f"Unknown method '{method}'. Use one of {INTEGRATION_METHODS}.")
    if batch_key not in ad.obs:
        cand = [c for c in ad.obs.columns if 1 < ad.obs[c].nunique() < ad.n_obs / 20]
        raise ToolError(f"'{batch_key}' not in obs. Candidate batch columns: {cand[:15]}")
    b = ad.obs[batch_key].astype(str).values
    nb = len(np.unique(b))
    if nb < 2:
        raise ToolError(f"'{batch_key}' has a single value; nothing to integrate.")
    # mixing before: on the PCA graph from embed
    if "X_pca_uncorrected" not in ad.obsm:
        ad.obsm["X_pca_uncorrected"] = ad.obsm["X_pca"].copy()
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep="X_pca_uncorrected")
    before = graph_mixing(ad, batch_key)
    notes: dict[str, Any] = {}
    X = ad.obsm["X_pca_uncorrected"]

    if method == "harmony":
        try:
            import harmonypy
        except ImportError:
            raise ToolError("harmonypy is not installed (pip install harmonypy).")
        meta = pd.DataFrame({batch_key: b})
        Z = np.asarray(harmonypy.run_harmony(np.asarray(X, np.float64), meta, [batch_key], theta=theta,
                                             verbose=False, random_state=0).Z_corr)
        if np.abs(Z - X).mean() < 1e-6:
            # Every Harmony cluster was single-batch, so the fitted correction is zero.
            # Softer assignments (larger sigma) let clusters span batches.
            Z = np.asarray(harmonypy.run_harmony(np.asarray(X, np.float64), meta, [batch_key], theta=theta,
                                                 sigma=0.5, verbose=False, random_state=0).Z_corr)
            notes["fallback"] = ("default Harmony made no correction (batches fully separated in its "
                                 "clusters); reran with sigma=0.5")
        rep = "X_pca_harmony"
        ad.obsm[rep] = Z.astype(np.float32)
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep=rep)
    elif method == "mnn":
        Z, pairs = mnn_correct(np.asarray(X), b)
        rep = "X_pca_mnn"
        ad.obsm[rep] = Z
        notes["mnn_pairs_per_batch"] = pairs
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep=rep)
    elif method == "combat":
        tmp = ad[:, ad.var.highly_variable].copy()
        L = tmp.layers["lognorm"] if "lognorm" in tmp.layers else tmp.X
        dense = L.toarray() if hasattr(L, "toarray") else np.asarray(L)
        tmp = ad_module.AnnData(np.array(dense, dtype=np.float64, copy=True),
                                obs=pd.DataFrame({batch_key: b}, index=tmp.obs_names))
        sc.pp.combat(tmp, key=batch_key)
        tmp.X = np.array(tmp.X, dtype=np.float64, copy=True)  # combat can return a read-only view
        sc.pp.scale(tmp, max_value=10)
        sc.tl.pca(tmp, n_comps=X.shape[1])
        rep = "X_pca_combat"
        ad.obsm[rep] = tmp.obsm["X_pca"]
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep=rep)
    elif method == "scanorama":
        try:
            import scanorama
        except ImportError:
            raise ToolError("scanorama is not installed (pip install scanorama).")
        order = np.argsort(b, kind="stable")  # scanorama needs batches contiguous
        groups = [np.where(b[order] == g)[0] for g in np.unique(b[order])]
        Xo = np.asarray(X, np.float64)[order]
        datasets = [Xo[g] for g in groups]
        genes = [f"pc{i}" for i in range(X.shape[1])]
        integrated = scanorama.assemble(datasets, verbose=False, knn=20, sigma=15, approx=True, alpha=0.1, ds_names=None) \
            if hasattr(scanorama, "assemble") else None
        if integrated is None:
            raise ToolError("This scanorama version lacks assemble(); upgrade scanorama.")
        Zo = np.vstack(integrated)
        Z = np.empty_like(Zo)
        Z[order] = Zo
        rep = "X_scanorama"
        ad.obsm[rep] = Z.astype(np.float32)
        sc.pp.neighbors(ad, n_neighbors=n_neighbors, use_rep=rep)
    else:  # bbknn
        try:
            import bbknn
        except ImportError:
            raise ToolError("bbknn is not installed (pip install bbknn).")
        per_batch = max(1, int(round(n_neighbors / nb)))
        bbknn.bbknn(ad, batch_key=batch_key, use_rep="X_pca_uncorrected", neighbors_within_batch=per_batch)
        rep = "X_pca_uncorrected"
        notes["neighbors_within_batch"] = per_batch
        notes["mixing_caveat"] = ("bbknn draws neighbours from every batch by construction, so "
                                  "mixing_after is high regardless; judge it by whether clusters "
                                  "stop splitting by batch (e.g. cluster x batch composition)")

    sc.tl.umap(ad, random_state=0)
    after = graph_mixing(ad, batch_key)
    ad.obsm["X_pca"] = ad.obsm[rep] if method != "bbknn" else ad.obsm["X_pca_uncorrected"]
    ad.uns["integration"] = {"method": method, "batch_key": batch_key, "rep": rep}
    sizes = pd.Series(b).value_counts()
    out = {"method": method, "batch_key": batch_key, "n_batches": nb, "smallest_batch": int(sizes.min()),
           "largest_batch": int(sizes.max()), "mixing_before": _r(before), "mixing_after": _r(after)}
    out.update(notes)
    return out


@registry.register(
    "Leiden clustering at a given resolution. Returns cluster sizes and silhouette score in PCA space.",
    {"resolution": "Leiden resolution; higher gives more clusters"},
    modality="any", requires=['embed'], invariants=[inv_clusters()])
def cluster(ws: Workspace, resolution: float = 0.5) -> dict:
    import scanpy as sc
    from sklearn.metrics import silhouette_score
    ws.require("embed")
    ad = ws.adata
    sc.tl.leiden(ad, resolution=resolution, random_state=0, key_added="leiden",
                 flavor="igraph", n_iterations=2, directed=False)
    labels = ad.obs["leiden"]
    sizes = labels.value_counts().sort_index()
    n = len(sizes)
    sil = None
    if 1 < n < ad.n_obs:
        idx = np.random.default_rng(0).choice(ad.n_obs, min(3000, ad.n_obs), replace=False)
        sil = _r(silhouette_score(ad.obsm["X_pca"][idx], labels.values[idx]))
    ad.uns["cluster_resolution"] = resolution
    out = {"resolution": resolution, "n_clusters": int(n),
           "smallest_cluster_frac": _r(sizes.min() / ad.n_obs), "silhouette": sil}
    if n <= 20:
        out["sizes"] = {str(k): int(v) for k, v in sizes.items()}
    else:  # keep large outputs short: compact string instead of a 40-key object
        out["sizes"] = " ".join(f"{k}:{v}" for k, v in sizes.items())
    return out


@registry.register(
    "Split selected clusters into sub-clusters (Leiden restricted to those clusters) without "
    "changing the others. Use it when a cluster looks like a mix of cell types: a low-confidence "
    "annotation, a runner-up type close behind, or markers of two types in one cluster. "
    "Sub-clusters are named like '3,0', '3,1'. Re-run annotate afterwards. Several clusters may "
    "end up with the same label; that is expected.",
    {"cluster_ids": "Clusters to split, e.g. [\"3\", \"7\"]",
     "resolution": "Leiden resolution used inside each selected cluster (default 0.5)"},
    modality="any", requires=["cluster"])
def refine_clusters(ws: Workspace, cluster_ids: list, resolution: float = 0.5) -> dict:
    import scanpy as sc
    ad = ws.adata
    ids = [str(c) for c in cluster_ids]
    cats = [str(c) for c in ad.obs["leiden"].cat.categories]
    bad = [c for c in ids if c not in cats]
    if bad:
        raise ToolError(f"Unknown cluster ids {bad}. Current clusters: {cats}")
    before = {c: int((ad.obs["leiden"].astype(str) == c).sum()) for c in ids}
    lab = ad.obs["leiden"].astype(str).copy()
    for c in ids:  # one at a time: scanpy's restrict_to merges all listed clusters into one group
        tmp_key = "_refine_tmp"
        sc.tl.leiden(ad, resolution=resolution, restrict_to=("leiden", [c]), key_added=tmp_key,
                     random_state=0, flavor="igraph", n_iterations=2, directed=False)
        sub = ad.obs[tmp_key].astype(str)
        mask = (lab == c).values
        lab[mask] = [f"{c},{x.split(',', 1)[1]}" if "," in x else c for x in sub[mask]]
        del ad.obs[tmp_key]
    split = {}
    for c in ids:
        subs = lab[lab.str.startswith(c + ",")].value_counts()
        split[c] = {k: int(v) for k, v in subs.sort_index().items()} or {c: before[c]}
    ad.obs["leiden"] = lab.astype("category")
    # Keep each sub-cluster's parent label until annotate runs again, so a run can never end
    # unlabeled; mark them stale so the agents know to re-annotate.
    stale = "cell_type" in ad.obs
    if stale:
        ad.obs["cell_type"] = ad.obs["cell_type"].astype(str).astype("category")
        ad.uns["labels_stale"] = True
    return {"split": split, "n_clusters": int(ad.obs["leiden"].nunique()),
            "note": ("sub-clusters keep their parent's label for now; run annotate again to label them "
                     "individually") if stale else "run annotate to label the new clusters"}


@registry.register(
    "Cluster at several resolutions in one call and compare them (sc-best-practices: try several "
    "resolutions). Reports clusters, smallest cluster and silhouette for each, and keeps the labels "
    "as obs 'leiden_res<r>'. Then call cluster with the chosen resolution.",
    {"resolutions": "List of resolutions, e.g. [\"0.3\", \"0.6\", \"1.0\", \"1.5\", \"2.0\"]"},
    modality="any", requires=["embed"])
def cluster_scan(ws: Workspace, resolutions: list) -> dict:
    import scanpy as sc
    from sklearn.metrics import silhouette_score
    ad = ws.adata
    res = sorted({float(r) for r in resolutions})[:8]
    if not res:
        raise ToolError("Give at least one resolution")
    idx = np.random.default_rng(0).choice(ad.n_obs, min(3000, ad.n_obs), replace=False)
    rows = {}
    for r in res:
        key = f"leiden_res{r:g}"
        sc.tl.leiden(ad, resolution=r, random_state=0, key_added=key, flavor="igraph",
                     n_iterations=2, directed=False)
        lab = ad.obs[key]
        sizes = lab.value_counts()
        sil = _r(silhouette_score(ad.obsm["X_pca"][idx], lab.values[idx])) if 1 < len(sizes) < ad.n_obs else None
        rows[f"{r:g}"] = {"n_clusters": int(len(sizes)), "smallest_frac": _r(sizes.min() / ad.n_obs),
                          "silhouette": sil}
    return {"scan": rows, "note": "annotation is per cluster, so purer (more) clusters often label "
                                  "better than matching the expected number of cell types"}


@registry.register(
    "Marker evidence per cluster: for each cluster's assigned cell type, the fraction of cells "
    "expressing each of its markers vs the rest of the data; a marker counts as present only if it "
    "is detected often enough AND enriched in the cluster. Also gives the best competing type. "
    "Use it to check annotations against expression ('known marker expression is the most accepted "
    "support for a cell type annotation').",
    {"marker_json": "Panel {cell_type: [genes]} to check (normally the one passed to annotate)",
     "min_frac": "A marker counts as present if expressed in at least this fraction of the cluster",
     "min_enrichment": "...and detected at least this many times more often than in other cells"},
    modality="rna", requires=["cluster"])
def marker_table(ws: Workspace, marker_json: str, min_frac: float = 0.2, min_enrichment: float = 1.5) -> dict:
    import scipy.sparse as sp
    ad = ws.adata
    try:
        panel = json.loads(marker_json)
    except json.JSONDecodeError as e:
        raise ToolError(f"marker_json is not valid JSON: {e}")
    X = ad.layers["lognorm"] if "lognorm" in ad.layers else ad.X
    lab = ad.obs["leiden"].astype(str)
    assigned = ad.obs["cell_type"].astype(str) if "cell_type" in ad.obs else None
    genes_all = sorted({g for gs in panel.values() for g in gs if g in ad.var_names})
    if not genes_all:
        raise ToolError("None of the panel genes are in this dataset.")
    cols = [ad.var_names.get_loc(g) for g in genes_all]
    D = X[:, cols]
    D = (D > 0).toarray() if sp.issparse(D) else (np.asarray(D) > 0)
    rows = {}
    for cl in sorted(lab.unique(), key=lambda c: (len(c), c)):
        m = (lab == cl).values
        f_in = D[m].mean(0)
        f_out = D[~m].mean(0) if (~m).any() else np.zeros(len(genes_all))
        stat = {g: (fi, fo) for g, fi, fo in zip(genes_all, f_in, f_out)}

        def frac(genes):
            return {x: f"{stat[x][0]:.2f} (rest {stat[x][1]:.2f})" for x in genes if x in stat}

        def present(x):
            fi, fo = stat[x]
            return fi >= min_frac and fi >= min_enrichment * max(fo, 1e-3)
        support = {ct: frac(gs) for ct, gs in panel.items()}
        score = {ct: (np.mean([present(x) for x in gs if x in stat]) if any(x in stat for x in gs) else 0.0)
                 for ct, gs in panel.items()}
        best = sorted(score, key=score.get, reverse=True)
        a = assigned[m].iloc[0] if assigned is not None else None
        row = {"n_cells": int(m.sum()), "assigned": a, "best_by_markers": best[0],
               "markers_present": f"{score.get(a, 0):.0%}" if a in score else None,
               "assigned_markers": support.get(a) if a in support else None}
        if len(best) > 1:
            row["runner_up"] = f"{best[1]} ({score[best[1]]:.0%} of markers present)"
        if a is not None and a in score and best[0] != a and score[best[0]] > score[a]:
            row["flag"] = f"markers favour {best[0]} over the assigned {a}"
        rows[cl] = row
    flagged = [c for c, r in rows.items() if "flag" in r]
    return {"clusters": rows, "flagged_clusters": flagged}


@registry.register(
    "Check whether rare clusters are real new cell states or something more mundane. For each "
    "cluster (default: every cluster under max_frac of cells) it tests, in order: low quality "
    "(high mito AND few genes), doublets (Scrublet score / predicted doublets, high counts), "
    "donor-specific (most cells from one donor), and resemblance to a KNOWN normal cell type in a "
    "reference marker database (PanglaoDB by default). Only clusters passing all four are "
    "'candidate' new states. Use before claiming any rare population is novel or disease-specific.",
    {"cluster_ids": "Clusters to check (default: all rare clusters)",
     "max_frac": "Clusters smaller than this fraction of cells count as rare (default 0.02)",
     "batch_key": "obs column with donor/sample identity (strongly recommended)",
     "reference": "'panglaodb' (default), a GMT path, or empty to use the workspace reference"},
    modality="rna", requires=["cluster"])
def rare_cluster_check(ws: Workspace, cluster_ids: list | None = None, max_frac: float = 0.02,
                       batch_key: str = "", reference: str = "") -> dict:
    import anndata as ad_module
    import scanpy as sc
    from .knowledge import load_reference, normal_type_match
    ad = ws.adata
    lab = ad.obs["leiden"].astype(str)
    sizes = lab.value_counts()
    ids = [str(c) for c in cluster_ids] if cluster_ids else [c for c, n in sizes.items() if n / ad.n_obs < max_frac]
    bad = [c for c in ids if c not in sizes.index]
    if bad:
        raise ToolError(f"Unknown clusters {bad}")
    if not ids:
        return {"clusters": {}, "note": f"no clusters under {max_frac:.0%} of cells"}
    if batch_key and batch_key not in ad.obs:
        raise ToolError(f"'{batch_key}' not in obs")
    ref = load_reference(reference or ws.reference or "panglaodb")
    if "doublet_score" not in ad.obs:
        c = doublet_calls(ad, batch_key if batch_key in ad.obs else "", "consensus")
        ad.obs["doublet_score"] = c["score"]
        ad.obs["predicted_doublet"] = c["pred"]

    def d(col, m):
        if col not in ad.obs:
            return None
        a, b = ad.obs[col].values[m].astype(float), ad.obs[col].values[~m].astype(float)
        sdv = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2) if len(a) > 2 and len(b) > 2 else 0
        return float((a.mean() - b.mean()) / sdv) if sdv > 0 else 0.0

    out = {}
    for c in ids:
        m = (lab == c).values
        r: dict[str, Any] = {"n_cells": int(m.sum()), "frac": _r(m.mean(), 4)}
        mt, ng, tc = d("pct_counts_mt", m), d("n_genes_by_counts", m), d("total_counts", m)
        r["qc_cohen_d"] = {"pct_counts_mt": _r(mt) if mt is not None else None,
                           "n_genes": _r(ng) if ng is not None else None,
                           "total_counts": _r(tc) if tc is not None else None}
        dbl_frac = float(ad.obs["predicted_doublet"].values[m].mean())
        dbl_z = d("doublet_score", m)
        r["doublets"] = {"predicted_frac": _r(dbl_frac), "score_cohen_d": _r(dbl_z)}
        if batch_key:
            share = ad.obs[batch_key].astype(str)[m].value_counts(normalize=True)
            overall = ad.obs[batch_key].astype(str).value_counts(normalize=True)
            top = share.index[0]
            r["donors"] = {"top": top, "share_in_cluster": _r(share.iloc[0]), "share_overall": _r(overall[top]),
                           "n_donors_present": int((share > 0.02).sum())}
        matches = normal_type_match(ad, m, ref) if ref else []
        r["reference_matches"] = [f"{t} ({s:.0%} of markers)" for t, s in matches]
        reasons = []
        if mt is not None and ng is not None and mt > 0.8 and ng < -0.8:
            verdict = "low_quality"; reasons.append("high mito fraction and few genes detected")
        elif dbl_frac >= 0.5 or (dbl_z is not None and dbl_z >= 1.5 and (tc or 0) >= 0.8):
            verdict = "doublets"; reasons.append("high doublet score / many predicted doublets")
        elif batch_key and r["donors"]["share_in_cluster"] >= 0.8 and r["donors"]["share_overall"] <= 0.6:
            verdict = "donor_specific"; reasons.append(f"{r['donors']['share_in_cluster']:.0%} of cells from {top}")
        elif matches and matches[0][1] >= 0.3:
            verdict = "known_normal_type"; reasons.append(f"matches reference type {matches[0][0]}")
        else:
            verdict = "candidate"; reasons.append("passes quality, doublet, donor and known-type checks")
        r["verdict"], r["why"] = verdict, "; ".join(reasons)
        out[c] = r
    counts = pd.Series([v["verdict"] for v in out.values()]).value_counts().to_dict()
    return {"clusters": out, "summary": counts,
            "note": "'candidate' means not explained by artifacts or a known type in the reference; "
                    "it still needs independent replication before any biological claim"}


@registry.register(
    "Find marker genes per cluster (Wilcoxon). Returns top markers with log fold-change.",
    {"n_genes": "Markers to report per cluster (max 10)"},
    modality="rna", requires=['cluster'], invariants=[])
def find_markers(ws: Workspace, n_genes: int = 6) -> dict:
    import scanpy as sc
    ws.require("cluster")
    ad = ws.adata
    n_genes = int(max(1, min(n_genes, 10)))  # capped: 40 clusters x 25 genes floods the context
    sc.tl.rank_genes_groups(ad, "leiden", method="wilcoxon", use_raw=False,
                            layer="lognorm" if "lognorm" in ad.layers else None)
    out = {}
    for cl in ad.obs["leiden"].cat.categories:
        df = sc.get.rank_genes_groups_df(ad, group=cl).head(n_genes)
        out[str(cl)] = " ".join(f"{g}({lfc:.1f})" for g, lfc in zip(df.names, df.logfoldchanges))
    return {"markers": out, "note": "gene(log2 fold change vs rest), top genes per cluster"}


@registry.register(
    "Score clusters against a marker panel and assign each cluster its best cell type. "
    "marker_json is required: write a panel for the cell types expected in this tissue. If the task "
    "gives allowed labels, use exactly those names. Low-confidence clusters are flagged.",
    {"marker_json": "JSON object {cell_type: [marker genes]} for this tissue (required)",
     "min_margin": "Minimum gap (in z-score units) between best and runner-up type to call it confident"},
    modality="rna", requires=['cluster'], invariants=[inv_annotation()])
def annotate(ws: Workspace, marker_json: str = "", min_margin: float = 0.3) -> dict:
    """Cluster-level marker scoring.

    For each marker gene, take its mean log-normalized expression per cluster and z-score
    it across clusters. A cell type's score in a cluster is the mean z of its markers.
    Z-scoring per gene stops highly expressed genes from outvoting weak but specific
    markers (e.g. CD8A vs LDHB).
    """
    import scipy.sparse as sp
    ws.require("cluster")
    ad = ws.adata
    if not marker_json:
        need = f" covering these labels: {ws.allowed_labels}" if ws.allowed_labels else ""
        raise ToolError(
            "Pass marker_json: a panel of marker genes for the cell types expected in THIS tissue"
            f"{need}. Use find_markers output and known biology. There is no default panel "
            f"(a generic one would mislabel tissue-specific types). Example format: "
            f'{{"T cell": ["CD3D", "CD3E"], "B cell": ["MS4A1", "CD79A"]}}')
    try:
        panel = json.loads(marker_json)
    except json.JSONDecodeError as e:
        raise ToolError(f"marker_json is not valid JSON: {e}")
    if not isinstance(panel, dict) or not panel:
        raise ToolError("marker_json must be a non-empty JSON object {cell_type: [genes]}")
    X = ad.layers["lognorm"] if "lognorm" in ad.layers else ad.X
    labels = ad.obs["leiden"]
    clusters = list(labels.cat.categories)
    genes = sorted({g for gs in panel.values() for g in gs if g in ad.var_names})
    if not genes:
        raise ToolError("None of the panel genes are in this dataset; pass a matching marker_json.")
    gidx = [ad.var_names.get_loc(g) for g in genes]
    means = []
    for cl in clusters:
        sub = X[(labels == cl).values][:, gidx]
        means.append(np.asarray(sub.mean(0)).ravel() if sp.issparse(sub) else sub.mean(0))
    M = pd.DataFrame(np.vstack(means), index=clusters, columns=genes)
    Z = (M - M.mean()) / M.std(ddof=0).replace(0, np.nan)
    Z = Z.fillna(0)
    used, missing = {}, {}
    for ct, gs in panel.items():
        g = [x for x in gs if x in genes]
        if g:
            used[ct] = g
        missing_g = [x for x in gs if x not in ad.var_names]
        if missing_g:
            missing[ct] = missing_g
    S = pd.DataFrame({ct: Z[g].mean(1) for ct, g in used.items()})
    calls, flagged = {}, []
    for cl, row in S.iterrows():
        top = row.sort_values(ascending=False)
        best = top.index[0]
        margin = top.iloc[0] - (top.iloc[1] if len(top) > 1 else 0)
        label = best if margin >= min_margin else f"Unresolved ({best}?)"
        if margin < min_margin:
            flagged.append(str(cl))
        calls[str(cl)] = {"cell_type": label, "score": _r(top.iloc[0]), "margin": _r(margin),
                          "runner_up": str(top.index[1]) if len(top) > 1 else None}
    ad.obs["cell_type"] = labels.map({k: v["cell_type"] for k, v in calls.items()}).astype("category")
    ad.uns.pop("labels_stale", None)
    ad.uns["annotate_panel"] = json.dumps(panel)
    out = {"panel_types_used": list(used), "calls": calls, "low_confidence_clusters": flagged}
    if missing:
        out["genes_not_in_data"] = missing
    if ws.allowed_labels:
        allowed = set(ws.allowed_labels) | {"Unresolved"}
        outside = sorted({v["cell_type"] for v in calls.values()
                          if v["cell_type"] not in allowed and not v["cell_type"].startswith("Unresolved")})
        uncovered = sorted(set(ws.allowed_labels) - set(used))
        if outside:
            out["labels_outside_allowed"] = outside
        if uncovered:
            out["allowed_labels_without_markers"] = uncovered
    return out


@registry.register(
    "Save a UMAP plot coloured by an obs column (e.g. 'leiden', 'cell_type', 'pct_counts_mt').",
    {"color": "obs column or gene name to colour by"},
    modality="any", requires=['embed'], invariants=[])
def plot_umap(ws: Workspace, color: str = "leiden") -> dict:
    import logging
    import matplotlib
    matplotlib.use("Agg")
    logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)  # quiet missing-Helvetica spam
    import matplotlib.pyplot as plt
    import scanpy as sc
    ws.require("embed")
    ad = ws.adata
    if color not in ad.obs.columns and color not in ad.var_names:
        raise ToolError(f"'{color}' is not an obs column or gene")
    ws.out_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams["font.family"] = ["Helvetica", "Arial", "DejaVu Sans"]
    fig = sc.pl.umap(ad, color=color, show=False, return_fig=True, frameon=False,
                     color_map="viridis", palette="tab20")
    path = ws.out_dir / f"umap_{color}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    ws.artifacts.append(str(path))
    return {"saved": str(path)}


@registry.register(
    "Evidence-based quality scorecard for the current result: share of cells whose label is backed "
    "by its markers, Unresolved share, labels outside the allowed list, stale/missing labels, QC "
    "retention and open invariant violations. Splits issues into BLOCKING (labels likely wrong) and "
    "ADVISORY (worth fixing, but not grounds to reject), and gives a recommended verdict.",
    {}, modality="any", requires=["load_data"])
def quality_report(ws: Workspace) -> dict:
    ad = ws.adata
    panel = json.loads(ad.uns["annotate_panel"]) if "annotate_panel" in ad.uns else None
    retention = None
    if "n_cells_loaded" in ad.uns:
        retention = ad.n_obs / max(int(ad.uns["n_cells_loaded"]), 1)
    # only the latest violation per tool is still open
    latest = {}
    for v in ws.violations:
        latest[v["tool"]] = v
    return quality_scorecard(ad, panel, ws.allowed_labels or None, retention, list(latest.values()))


@registry.register("Summarise the current dataset state: steps done, shape, clusters, annotations.")
def inspect_state(ws: Workspace) -> dict:
    if ws.adata is None:
        return {"loaded": False}
    ad = ws.adata
    s: dict[str, Any] = {"loaded": True, "source_path": ws.source_path, "steps_done": ws.history,
                         "n_cells": int(ad.n_obs),
                         "n_genes": int(ad.n_vars), "artifacts": ws.artifacts}
    if "integration" in ad.uns:
        s["integration"] = dict(ad.uns["integration"])
    if ad.uns.get("labels_stale"):
        s["warning"] = "cell_type labels predate the last refine_clusters; run annotate again"
    if "leiden" in ad.obs:
        s["n_clusters"] = int(ad.obs["leiden"].nunique())
    if "cell_type" in ad.obs:
        s["cell_type_counts"] = {str(k): int(v) for k, v in ad.obs["cell_type"].value_counts().items()}
    return s


@registry.register(
    "Write the processed AnnData to disk as .h5ad.",
    {"filename": "Output file name inside the output directory"})
def save_data(ws: Workspace, filename: str = "processed.h5ad") -> dict:
    ws.require("load_data")
    ws.out_dir.mkdir(parents=True, exist_ok=True)
    path = ws.out_dir / Path(filename).name  # no path traversal
    ws.adata.write_h5ad(path)
    ws.artifacts.append(str(path))
    return {"saved": str(path)}
