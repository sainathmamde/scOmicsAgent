"""Doublet detection: DoubletFinder-style pANN, Scrublet, and their consensus.

doubletfinder_scores reimplements the published DoubletFinder method (McGinnis, Murrow & Gartner,
Cell Systems 2019) in Python. It is our implementation from the paper's description, not the
authors' R code:
  1. make artificial doublets by averaging the raw counts of random cell pairs (pN of the merged data)
  2. normalize, select variable genes, scale and run PCA on real + artificial cells
  3. pANN = fraction of each real cell's k nearest neighbors that are artificial (k = pK x merged cells)
  4. call the top nExp cells, nExp = expected doublet rate x cells, minus the expected homotypic share
pK is chosen per sample by the mean-variance-normalized bimodality coefficient (BCmvn) over a pN x pK
sweep, as in the original. Neighborhoods are capped at MAX_K cells to keep the sweep tractable.
Run per sample (capture), never on several samples pooled, and after removing low-quality cells.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

PN_GRID = (0.05, 0.1, 0.15, 0.2, 0.25, 0.3)
PK_GRID = (0.0005, 0.001, 0.005) + tuple(round(x, 2) for x in np.arange(0.01, 0.31, 0.01))
MAX_K = 300


def expected_doublet_rate(n_cells: int) -> float:
    """10x Chromium rule of thumb: ~0.8% doublets per 1,000 cells recovered."""
    return float(np.clip(0.008 * n_cells / 1000, 0.005, 0.25))


def homotypic_fraction(labels) -> float:
    """Share of doublets formed by two cells of the same type (DoubletFinder's modelHomotypic)."""
    p = pd.Series(labels).value_counts(normalize=True).values
    return float((p ** 2).sum())


def _bimodality(x: np.ndarray) -> float:
    from scipy.stats import kurtosis, skew
    n = len(x)
    if n < 4 or np.std(x) == 0:
        return 0.0
    g, k = skew(x), kurtosis(x)  # excess kurtosis
    return float((g ** 2 + 1) / (k + 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))))


def _embed(counts: sp.csr_matrix, n_pcs: int, n_hvg: int, seed: int) -> np.ndarray:
    import anndata as ad
    import scanpy as sc
    a = ad.AnnData(counts.astype(np.float32))
    sc.pp.normalize_total(a, target_sum=1e4)
    sc.pp.log1p(a)
    sc.pp.highly_variable_genes(a, n_top_genes=min(n_hvg, a.n_vars - 1), flavor="seurat")
    a = a[:, a.var.highly_variable].copy()
    sc.pp.scale(a, max_value=10)
    sc.pp.pca(a, n_comps=min(n_pcs, a.n_vars - 1, a.n_obs - 1), random_state=seed)
    return a.obsm["X_pca"]


def _pann_all_k(counts: sp.csr_matrix, pN: float, ks: list[int], n_pcs: int, n_hvg: int,
                rng: np.random.Generator, seed: int) -> dict[int, np.ndarray]:
    """pANN of the real cells for every k in ks, from one simulation at proportion pN."""
    from sklearn.neighbors import NearestNeighbors
    n = counts.shape[0]
    n_art = int(round(n * pN / (1 - pN)))
    i, j = rng.integers(0, n, n_art), rng.integers(0, n, n_art)
    art = (counts[i] + counts[j]) * 0.5
    pcs = _embed(sp.vstack([counts, sp.csr_matrix(art)]).tocsr(), n_pcs, n_hvg, seed)
    kmax = min(max(ks), pcs.shape[0] - 1)
    idx = NearestNeighbors(n_neighbors=kmax + 1).fit(pcs).kneighbors(pcs[:n], return_distance=False)[:, 1:]
    is_art = (idx >= n).astype(np.float32)
    csum = np.cumsum(is_art, axis=1)
    return {k: csum[:, min(k, kmax) - 1] / min(k, kmax) for k in ks}


def doubletfinder_scores(counts, pN: float = 0.25, pK: float | None = None, n_pcs: int = 10,
                         n_hvg: int = 2000, seed: int = 0) -> dict:
    """One sample of raw counts -> {'pANN': array, 'pK': chosen pK, 'bcmvn': {pK: value}}."""
    counts = sp.csr_matrix(counts, dtype=np.float32)
    n = counts.shape[0]
    rng = np.random.default_rng(seed)

    def k_of(pk, pn):
        return int(round(pk * n / (1 - pn)))
    bcmvn = {}
    if pK is None:
        pks = [pk for pk in PK_GRID if 5 <= k_of(pk, 0.3) and k_of(pk, 0.05) <= MAX_K] or [PK_GRID[0]]
        bc = {pk: [] for pk in pks}
        for pn in PN_GRID:
            ks = {pk: max(k_of(pk, pn), 2) for pk in pks}
            pann = _pann_all_k(counts, pn, sorted(set(ks.values())), n_pcs, n_hvg, rng, seed)
            for pk in pks:
                bc[pk].append(_bimodality(pann[ks[pk]]))
        bcmvn = {pk: float(np.mean(v) / (np.var(v) + 1e-12)) for pk, v in bc.items()}
        pK = max(bcmvn, key=bcmvn.get)
    k = max(min(k_of(pK, pN), MAX_K), 2)
    pann = _pann_all_k(counts, pN, [k], n_pcs, n_hvg, rng, seed)[k]
    return {"pANN": pann, "pK": float(pK), "k": k, "bcmvn": bcmvn}


def call_top(scores: np.ndarray, n_call: int) -> np.ndarray:
    calls = np.zeros(len(scores), dtype=bool)
    if n_call > 0:
        calls[np.argsort(-scores, kind="stable")[:n_call]] = True
    return calls
