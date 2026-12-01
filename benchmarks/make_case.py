"""Turn any annotated .h5ad (CELLxGENE or your own) into a scAgent benchmark case.

Writes three files to data/:
  <name>_counts.h5ad   raw integer counts, gene symbols as var_names, no labels
  <name>_labels.csv    barcode,label answer key
  <name>_case.json     EvalCase spec (goal, label vocabulary, source)

Handles CELLxGENE conventions: counts in .raw.X (X is normalized), Ensembl IDs as
var_names with symbols in var['feature_name'], ontology labels in obs['cell_type'].

Usage:
  python benchmarks/make_case.py --h5ad <path-or-url> --name lung_2026
  python benchmarks/make_case.py --h5ad my.h5ad --name mine --label-col celltype --counts-layer counts
Options:
  --label-col        obs column with published labels (default: cell_type)
  --counts-layer     layer holding raw counts if not .raw.X / X
  --max-cells        stratified subsample for speed (default 30000; 0 = keep all)
  --min-type-cells   drop label classes with fewer cells from the answer key (default 10)
  --no-vocab         don't give the agents the label names (harder; naming is then fuzzy-matched)
  --batch-cols       obs columns to keep for integration (default: any of donor_id, sample_id,
                     batch, library_id that exist). Labels are never kept.
"""
import argparse
import json
import urllib.request
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

GOAL = ("QC, cluster and annotate the cell types in this {tissue}dataset at the resolution of the "
        "published annotation.")


def is_counts(X, n=2000) -> bool:
    s = X[: min(n, X.shape[0])]
    v = s.data if sp.issparse(s) else np.asarray(s).ravel()
    v = v[: 200000]
    return v.size > 0 and (v >= 0).all() and np.allclose(v, np.round(v))


def pick_counts(a: ad.AnnData, layer: str | None):
    if layer:
        if layer not in a.layers:
            raise SystemExit(f"layer '{layer}' not found; layers: {list(a.layers)}")
        return a.layers[layer], a.var_names, "layers['%s']" % layer, a.var
    if a.raw is not None and is_counts(a.raw.X):
        return a.raw.X, a.raw.var_names, ".raw.X", a.raw.var
    if is_counts(a.X):
        return a.X, a.var_names, "X", a.var
    for k in ("counts", "raw_counts", "count"):
        if k in a.layers and is_counts(a.layers[k]):
            return a.layers[k], a.var_names, f"layers['{k}']", a.var
    raise SystemExit("No raw counts found in .raw.X, X or layers; pass --counts-layer.")


def symbols(var_names, var: pd.DataFrame) -> pd.Index:
    for col in ("feature_name", "gene_symbols", "gene_name", "symbol", "gene_ids_symbol"):
        if col in var.columns:
            s = var[col].astype(str).str.replace(r"_ENSG\d+$", "", regex=True)
            return pd.Index(s.values)
    return pd.Index(var_names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--h5ad", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--label-col", default="cell_type")
    ap.add_argument("--counts-layer", default=None)
    ap.add_argument("--max-cells", type=int, default=30000)
    ap.add_argument("--min-type-cells", type=int, default=10)
    ap.add_argument("--no-vocab", action="store_true")
    ap.add_argument("--out", default="data")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch-cols", default="auto")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    src = a.h5ad
    if src.startswith("http"):
        local = out / f"{a.name}_source.h5ad"
        if not local.exists():
            print(f"Downloading {src} ...")
            urllib.request.urlretrieve(src, local)
        src = str(local)

    A = ad.read_h5ad(src)
    print(A)
    if a.label_col not in A.obs:
        raise SystemExit(f"'{a.label_col}' not in obs; columns: {list(A.obs.columns)}")
    if "is_primary_data" in A.obs and A.obs["is_primary_data"].dtype == bool and not A.obs["is_primary_data"].all():
        keep = A.obs["is_primary_data"].values
        print(f"Keeping {keep.sum():,} primary cells of {A.n_obs:,}")
        A = A[keep].copy()

    labels = A.obs[a.label_col].astype(str)
    vc = labels.value_counts()
    rare = vc[vc < a.min_type_cells].index
    if len(rare):
        print(f"Dropping {len(rare)} classes with < {a.min_type_cells} cells: {list(rare)}")
    keep = ~labels.isin(rare)
    A, labels = A[keep.values], labels[keep.values]

    if a.max_cells and A.n_obs > a.max_cells:
        rng = np.random.default_rng(a.seed)
        frac = a.max_cells / A.n_obs
        idx = []
        for lab, grp in pd.Series(np.arange(A.n_obs), index=labels.values).groupby(level=0):
            k = max(min(len(grp), a.min_type_cells), int(round(len(grp) * frac)))
            idx.extend(rng.choice(grp.values, k, replace=False))
        idx = np.sort(np.array(idx))
        print(f"Stratified subsample: {len(idx):,} of {A.n_obs:,} cells")
        A, labels = A[idx], labels.iloc[idx]

    X, vnames, where, var = pick_counts(A, a.counts_layer)
    X = sp.csr_matrix(X).astype(np.float32)
    genes = symbols(vnames, var)
    if a.batch_cols == "auto":
        bcols = [c for c in ("donor_id", "sample_id", "batch", "library_id") if c in A.obs]
    else:
        bcols = [c for c in a.batch_cols.split(",") if c]
    bcols = [c for c in bcols if c != a.label_col and c in A.obs]
    obs = pd.DataFrame({c: A.obs[c].astype(str).values for c in bcols}, index=A.obs_names.astype(str))
    counts = ad.AnnData(X, obs=obs, var=pd.DataFrame(index=genes))
    counts.var_names_make_unique()
    counts.write_h5ad(out / f"{a.name}_counts.h5ad")

    pd.DataFrame({"barcode": counts.obs_names, "label": labels.values}).to_csv(
        out / f"{a.name}_labels.csv", index=False)

    tissue = ""
    if "tissue" in A.obs:
        t = A.obs["tissue"].astype(str).value_counts()
        tissue = f"human {t.index[0]} " if len(t) else ""
    organism = str(A.obs["organism"].iloc[0]) if "organism" in A.obs else ""
    mt = "mt-" if "mus" in organism.lower() else "MT-"
    vocab = sorted(labels.unique())
    case = {"name": a.name, "data_path": str(out / f"{a.name}_counts.h5ad"),
            "goal": GOAL.format(tissue=tissue) + f" Mitochondrial genes start with '{mt}'.",
            "labels_csv": str(out / f"{a.name}_labels.csv"),
            "label_vocab": [] if a.no_vocab else vocab,
            "source": a.h5ad}
    (out / f"{a.name}_case.json").write_text(json.dumps(case, indent=2))

    print(f"\nCounts from {where}: {counts.n_obs:,} cells x {counts.n_vars:,} genes "
          f"(example genes: {list(counts.var_names[:5])})")
    if bcols:
        print("Batch columns kept:", {c: int(obs[c].nunique()) for c in bcols})
    print(f"Answer key: {len(vocab)} classes")
    print(labels.value_counts().to_string())
    print(f"\nCase written to {out / (a.name + '_case.json')}")


if __name__ == "__main__":
    main()
