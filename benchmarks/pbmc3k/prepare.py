"""Build the PBMC 3k benchmark case: raw counts + published labels.

Source: the cellxgene example dataset (github.com/chanzuckerberg/cellxgene,
example-dataset/pbmc3k.h5ad), which is the Scanpy/Seurat PBMC 3k tutorial
object with its published 8-type annotation in obs['louvain'].

That file's .raw holds log1p(raw counts) for all 13,714 genes, so the integer
counts come back exactly with expm1. The script checks that they are integers
and that each cell's total matches obs['n_counts'].

Usage: python benchmarks/pbmc3k/prepare.py [path/to/pbmc3k_cxg.h5ad] [outdir]
"""
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

URL = "https://raw.githubusercontent.com/chanzuckerberg/cellxgene/main/example-dataset/pbmc3k.h5ad"


def main(src="data/pbmc3k_cxg.h5ad", out="data"):
    src, out = Path(src), Path(out)
    if not src.exists():
        import urllib.request
        src.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, src)
    a = ad.read_h5ad(src)
    lognorm = a.raw.X.tocsr() if sp.issparse(a.raw.X) else sp.csr_matrix(a.raw.X)
    totals = a.obs["n_counts"].to_numpy()
    counts = lognorm.copy()
    counts.data = np.expm1(counts.data)
    err = np.abs(counts.data - np.round(counts.data)).max()
    assert err < 1e-2, f"counts are not integers (max deviation {err})"
    counts.data = np.round(counts.data)
    counts = counts.astype(np.float32).tocsr()
    assert np.allclose(np.asarray(counts.sum(1)).ravel(), totals, rtol=1e-3)

    raw = ad.AnnData(counts, obs=pd.DataFrame(index=a.obs_names), var=pd.DataFrame(index=a.raw.var_names))
    out.mkdir(parents=True, exist_ok=True)
    raw.write_h5ad(out / "pbmc3k_counts.h5ad")
    a.obs["louvain"].rename("label").rename_axis("barcode").to_csv(out / "pbmc3k_labels.csv")
    print(f"{raw.n_obs} cells x {raw.n_vars} genes, max |count - int| = {err:.2e}")
    print(a.obs["louvain"].value_counts().to_string())


if __name__ == "__main__":
    main(*sys.argv[1:])
