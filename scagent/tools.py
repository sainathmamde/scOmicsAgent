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
    out_dir: Path = Path("scagent_out")
    history: list[str] = field(default_factory=list)  # completed steps, in order
    artifacts: list[str] = field(default_factory=list)  # files written
    violations: list[dict] = field(default_factory=list)  # invariant failures, for the reviewer
    source_path: str = ""  # raw input, so later rounds can always find it
    modality: str = "rna"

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
        n = len(r["calls"])
        k = len(r["low_confidence_clusters"])
        if n and k / n > max_unresolved_frac:
            return f"{k}/{n} clusters have low-confidence annotations"
    return check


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
    ws.adata = ad
    ws.history = ["load_data"]
    ws.source_path = str(p)
    return {"n_cells": int(ad.n_obs), "n_genes": int(ad.n_vars),
            "obs_columns": list(ad.obs.columns)[:30], "example_genes": list(ad.var_names[:10])}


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
    sc.pp.calculate_qc_metrics(ad, qc_vars=["mt"], inplace=True, percent_top=None, log1p=False)
    q = [0.01, 0.05, 0.5, 0.95, 0.99]
    desc = lambda col: {f"q{int(k*100)}": _r(v, 1) for k, v in ad.obs[col].quantile(q).items()}
    return {"n_cells": int(ad.n_obs), "n_mito_genes": int(ad.var["mt"].sum()),
            "total_counts": desc("total_counts"), "n_genes_by_counts": desc("n_genes_by_counts"),
            "pct_counts_mt": desc("pct_counts_mt")}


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
    "Normalize to target_sum counts per cell, log1p transform, and select highly variable genes.",
    {"target_sum": "Counts per cell after normalization", "n_top_genes": "Number of HVGs"},
    modality="rna", requires=['load_data'], invariants=[inv_finite_nonneg])
def normalize_hvg(ws: Workspace, target_sum: float = 1e4, n_top_genes: int = 2000) -> dict:
    import scanpy as sc
    ws.require("load_data")
    ad = ws.adata
    ad.X = ad.layers["counts"].copy()
    sc.pp.normalize_total(ad, target_sum=target_sum)
    sc.pp.log1p(ad)
    ad.layers["lognorm"] = ad.X.copy()
    n_top = min(n_top_genes, ad.n_vars)
    sc.pp.highly_variable_genes(ad, n_top_genes=n_top, flavor="seurat")
    return {"n_hvg": int(ad.var.highly_variable.sum()),
            "top_hvgs": list(ad.var.sort_values("dispersions_norm", ascending=False).index[:15])}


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
    sc.pp.neighbors(ad, n_neighbors=n_neighbors, n_pcs=n_pcs, use_rep="X_pca")
    sc.tl.umap(ad, random_state=0)
    vr = ad.uns["pca"]["variance_ratio"]
    return {"n_pcs": n_pcs, "var_explained_first5": [_r(v) for v in vr[:5]],
            "cum_var_explained": _r(vr.sum())}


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
    "Pass marker_json to override the built-in panel. Low-confidence clusters are flagged.",
    {"marker_json": "Optional JSON object {cell_type: [genes]}; empty uses the built-in panel",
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
    try:
        panel = json.loads(marker_json) if marker_json else DEFAULT_MARKERS
    except json.JSONDecodeError as e:
        raise ToolError(f"marker_json is not valid JSON: {e}")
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
    out = {"panel_types_used": list(used), "calls": calls, "low_confidence_clusters": flagged}
    if missing:
        out["genes_not_in_data"] = missing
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


@registry.register("Summarise the current dataset state: steps done, shape, clusters, annotations.")
def inspect_state(ws: Workspace) -> dict:
    if ws.adata is None:
        return {"loaded": False}
    ad = ws.adata
    s: dict[str, Any] = {"loaded": True, "source_path": ws.source_path, "steps_done": ws.history,
                         "n_cells": int(ad.n_obs),
                         "n_genes": int(ad.n_vars), "artifacts": ws.artifacts}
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
