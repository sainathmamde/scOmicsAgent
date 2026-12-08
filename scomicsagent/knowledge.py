"""Reference marker knowledge: judge labels against what the field says, not what the agent says.

Why: marker support computed from the agent's own panel is circular. A self-consistent but wrong
panel (say B-cell and monocyte markers swapped) labels clusters wrongly and still scores perfectly,
because each cluster does express the genes the agent listed for its label. Checking labels against
an independent reference database removes that loophole.

Reference: PanglaoDB cell-type marker sets (Franzén et al., Database 2019). Not bundled; fetched on
first use from a public mirror (theislab/expiMap_reproducibility) and cached, or pass a local .gmt.
Any GMT file (name, description, genes...) works, so a lab's own curated markers can be used.
"""
from __future__ import annotations

import os
import urllib.request
from pathlib import Path

import numpy as np

PANGLAO_URL = ("https://raw.githubusercontent.com/theislab/expiMap_reproducibility/main/"
               "metadata/PanglaoDB_markers_27_Mar_2020.gmt")


def fetch_panglaodb(cache_dir: str | Path | None = None) -> Path:
    cache = Path(cache_dir or os.environ.get("SCOMICSAGENT_CACHE", Path.home() / ".cache" / "scomicsagent"))
    cache.mkdir(parents=True, exist_ok=True)
    path = cache / "PanglaoDB_markers_27_Mar_2020.gmt"
    if not path.exists():
        urllib.request.urlretrieve(PANGLAO_URL, path)
    return path


def load_gmt(path: str | Path) -> dict[str, list[str]]:
    """GMT -> {cell type name: [genes]}. 'panglao_B_cells' becomes 'B cells'."""
    ref = {}
    for line in Path(path).read_text().splitlines():
        parts = [p.strip() for p in line.split("\t")]
        if len(parts) < 3:
            continue
        name = parts[0]
        if name.lower().startswith("panglao_"):
            name = name[8:]
        ref[name.replace("_", " ")] = [g for g in parts[2:] if g]
    return ref


def load_reference(ref: str | Path | dict | None) -> dict[str, list[str]] | None:
    """None -> None; 'panglaodb' -> fetched PanglaoDB; path -> GMT; dict -> as is."""
    if ref is None:
        return None
    if isinstance(ref, dict):
        return ref
    if str(ref).lower() == "panglaodb":
        return load_gmt(fetch_panglaodb())
    return load_gmt(ref)


def match_label(label: str, ref_types: list[str]) -> str | None:
    """Map a cell-type label to the most specific reference type whose name tokens are all in
    the label ('CD14-positive monocyte' -> 'Monocytes', 'endothelial cell of hepatic sinusoid'
    -> 'Endothelial cells', 'natural killer cell' -> 'NK cells'). None if nothing matches."""
    from .evaluate import _norm
    lt = set(_norm(label).split())
    if not lt or label.startswith("Unresolved"):
        return None
    best, best_n = None, 0
    for r in ref_types:
        rt = set(_norm(r).split())
        if rt and rt <= lt and len(rt) > best_n:
            best, best_n = r, len(rt)
    return best


def reference_panel(labels, ref: dict[str, list[str]], var_names) -> tuple[dict, list]:
    """{label: reference genes present in the data} for labels that map to the reference."""
    vs = set(var_names)
    panel, unmapped = {}, []
    for lab in sorted(set(map(str, labels))):
        r = match_label(lab, list(ref))
        genes = [g for g in ref.get(r, []) if g in vs] if r else []
        if r and len(genes) >= 3:
            panel[lab] = genes
        elif not lab.startswith("Unresolved"):
            unmapped.append(lab)
    return panel, unmapped


def reference_support(adata, ref: dict[str, list[str]]) -> dict:
    """Share of cells (in clusters whose label maps to the reference) whose label's REFERENCE
    markers fit at least as well as any other used label's reference markers."""
    from .tools import marker_support
    if "cell_type" not in adata.obs:
        return {"supported_frac": 0.0, "coverage": 0.0, "unmapped_labels": []}
    panel, unmapped = reference_panel(adata.obs["cell_type"], ref, adata.var_names)
    if not panel:
        return {"supported_frac": float("nan"), "coverage": 0.0, "unmapped_labels": unmapped}
    ms = marker_support(adata, panel)
    sizes = adata.obs["leiden"].astype(str).value_counts()
    mapped = {c: v for c, v in ms["clusters"].items() if v["label"] in panel}
    n_mapped = sum(int(sizes[c]) for c in mapped)
    n_sup = sum(int(sizes[c]) for c, v in mapped.items() if v["supported"])
    return {"supported_frac": n_sup / n_mapped if n_mapped else float("nan"),
            "coverage": n_mapped / adata.n_obs, "unmapped_labels": unmapped,
            "unsupported": {c: f"{v['label']} (reference fits {v['best_by_markers']} better)"
                            for c, v in mapped.items() if not v["supported"]}}


def normal_type_match(adata, cluster_mask, ref: dict[str, list[str]], top_n: int = 3,
                      min_frac: float = 0.2) -> list[tuple[str, float]]:
    """Which reference cell types does a group of cells most resemble? Score = share of a type's
    reference markers detected in >= min_frac of the group and enriched >= 2x vs other cells."""
    import scipy.sparse as sp
    X = adata.layers["lognorm"] if "lognorm" in adata.layers else adata.X
    vs = {g: i for i, g in enumerate(adata.var_names)}
    scores = []
    m = np.asarray(cluster_mask, bool)
    for t, genes in ref.items():
        idx = [vs[g] for g in genes if g in vs]
        if len(idx) < 5:
            continue
        D = X[:, idx]
        D = (D > 0).toarray() if sp.issparse(D) else (np.asarray(D) > 0)
        fi, fo = D[m].mean(0), D[~m].mean(0)
        ok = (fi >= min_frac) & (fi >= 2 * np.maximum(fo, 1e-3))
        scores.append((t, float(ok.mean())))
    return sorted(scores, key=lambda x: -x[1])[:top_n]
