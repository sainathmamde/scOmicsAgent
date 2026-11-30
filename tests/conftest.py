import numpy as np
import pandas as pd
import pytest
import anndata as ad
import scipy.sparse as sp

TYPES = {
    "T cell": ["CD3D", "CD3E", "IL7R", "TRAC"],
    "B cell": ["MS4A1", "CD79A", "CD79B"],
    "Monocyte": ["CD14", "LYZ", "S100A8", "FCGR3A"],
    "NK cell": ["NKG7", "GNLY", "KLRD1"],
}


def make_pbmc_like(n_per_type=250, n_filler=600, seed=0) -> ad.AnnData:
    """Synthetic counts: 4 cell types with real marker names, MT- genes, and some junk cells."""
    rng = np.random.default_rng(seed)
    markers = [g for gs in TYPES.values() for g in gs]
    mt = [f"MT-{x}" for x in ["CO1", "CO2", "ND1", "ND2", "ATP6"]]
    filler = [f"GENE{i}" for i in range(n_filler)]
    genes = markers + mt + filler
    blocks, labels = [], []
    base = rng.gamma(0.6, 1.0, len(genes))
    for t, gs in TYPES.items():
        mu = np.tile(base, (n_per_type, 1))
        # each type gets its own filler program too, so HVGs carry signal
        prog = rng.choice(n_filler, 40, replace=False) + len(markers) + len(mt)
        mu[:, prog] *= 4
        for g in gs:
            mu[:, genes.index(g)] = 12
        mu[:, len(markers):len(markers) + len(mt)] = 2.5
        blocks.append(rng.poisson(mu * rng.lognormal(0, 0.3, (n_per_type, 1))))
        labels += [t] * n_per_type
    # low-quality cells: few genes, high mito
    junk = rng.poisson(np.tile(base * 0.05, (60, 1)))
    junk[:, len(markers):len(markers) + len(mt)] = rng.poisson(40, (60, len(mt)))
    blocks.append(junk)
    labels += ["junk"] * 60
    X = sp.csr_matrix(np.vstack(blocks).astype(np.float32))
    a = ad.AnnData(X, obs=pd.DataFrame({"truth": labels}, index=[f"c{i}" for i in range(X.shape[0])]),
                   var=pd.DataFrame(index=genes))
    return a


@pytest.fixture
def h5ad_path(tmp_path):
    p = tmp_path / "pbmc_like.h5ad"
    make_pbmc_like().write_h5ad(p)
    return str(p)
