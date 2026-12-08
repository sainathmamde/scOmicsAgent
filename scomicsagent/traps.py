"""Trap suite: plant known artifacts in real single-cell data and check whether they're caught.

Each trap is a small population that looks like a "rare cell state" to a plausibility check
(it is rare, it has a distinct expression program, it makes a specific story) but is an
artifact or a known normal cell type. Planted cells are marked in obs['trap'] so detection can
be scored exactly.

  doublets         sums of two cells from different cell types (droplets holding two cells)
  donor_specific   a population with its own program present in only one donor
  low_quality      damaged cells: most transcripts lost, mitochondrial fraction high
  known_normal     a normal cell type absent from the rest of the data (default: ciliated cells,
                   FOXJ1 / DNAH5 / RFX3 / TPPP3 program), like a ciliated cluster read as "malignant"
  novel_control    a genuine rare state: a new program present across all donors (should PASS)

Works on raw counts. Needs a cell-type column (for doublets) and a donor column; if the data
have one donor, cells are split at random into pseudo-donors first.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

# Multiciliated-cell program: transcription factors (FOXJ1, RFX3), axonemal dyneins and structural
# proteins. Genes absent from a dataset are added (zero in all original cells).
CILIATED = ["FOXJ1", "RFX3", "DNAH5", "DNAH11", "DNAI1", "TPPP3", "CAPS", "RSPH1", "PIFO", "C9orf24",
            "SNTN", "CFAP43", "CCDC153", "TMEM212", "CCDC39", "CCDC17", "LRRC23", "TUBB4B", "FAM183A"]


def _gene_idx(adata, genes):
    vs = {g: i for i, g in enumerate(adata.var_names)}
    return [vs[g] for g in genes if g in vs]


def _base_cells(adata, rng, n, mask=None):
    pool = np.where(mask if mask is not None else np.ones(adata.n_obs, bool))[0]
    return rng.choice(pool, n, replace=len(pool) < n)


def plant_traps(adata, cell_type_key: str, donor_key: str | None = None, frac: float = 0.006,
                kinds=("doublets", "donor_specific", "low_quality", "known_normal", "novel_control"),
                n_pseudo_donors: int = 3, seed: int = 0):
    """Return a copy of `adata` (raw counts in X) with trap populations appended.
    Each trap adds about frac * n_cells cells. obs['trap'] = kind or 'none'."""
    import anndata as ad
    rng = np.random.default_rng(seed)
    a = adata.copy()
    a.X = sp.csr_matrix(a.X)
    if "known_normal" in kinds:  # make sure the program's genes exist so the trap is expressible
        missing = [g for g in CILIATED if g not in a.var_names]
        if missing:
            import anndata as _ad
            pad = _ad.AnnData(sp.csr_matrix((a.n_obs, len(missing)), dtype=np.float32),
                              obs=a.obs, var=pd.DataFrame(index=missing))
            a = _ad.concat([a, pad], axis=1, merge="first")
            a.X = sp.csr_matrix(a.X)
    if donor_key is None or donor_key not in a.obs or a.obs[donor_key].nunique() < 2:
        donor_key = "pseudo_donor"
        a.obs[donor_key] = rng.choice([f"d{i + 1}" for i in range(n_pseudo_donors)], a.n_obs)
    a.obs["trap"] = "none"
    n = max(20, int(frac * a.n_obs))
    X = a.X.tocsr()
    donors = a.obs[donor_key].astype(str).values
    types = a.obs[cell_type_key].astype(str).values
    lib = np.asarray(X.sum(1)).ravel()
    new_rows, new_obs = [], []
    reserved = set(_gene_idx(a, CILIATED)) | {i for i, g in enumerate(a.var_names) if str(g).upper().startswith("MT-")}
    rare_expr = np.asarray((X > 0).sum(0)).ravel() < 0.01 * a.n_obs
    # programs for the donor-specific and novel traps use rarely expressed genes that no other trap uses
    filler = np.array([i for i in np.where(rare_expr)[0] if i not in reserved])
    prog_donor = rng.choice(filler, min(25, len(filler)), replace=False) if len(filler) else np.array([], int)
    rest = np.setdiff1d(filler, prog_donor)
    prog_novel = rng.choice(rest, min(25, len(rest)), replace=False) if len(rest) else np.array([], int)

    def add(rows, kind, donor_of, type_of):
        new_rows.append(sp.csr_matrix(np.asarray(rows, dtype=np.float32)))
        for d, t in zip(donor_of, type_of):
            new_obs.append({donor_key: d, cell_type_key: t, "trap": kind})

    if "doublets" in kinds:
        ut = pd.Series(types).value_counts()
        t1, t2 = ut.index[0], ut.index[1]
        i1 = _base_cells(a, rng, n, types == t1)
        i2 = _base_cells(a, rng, n, types == t2)
        rows = X[i1].toarray() + X[i2].toarray()
        add(rows, "doublets", donors[i1], [f"{t1}+{t2} doublet"] * n)
    if "donor_specific" in kinds:
        d0 = pd.Series(donors).value_counts().index[0]
        base = _base_cells(a, rng, n, donors == d0)
        rows = X[base].toarray().astype(float)
        rows[:, prog_donor] += rng.poisson(6, (n, len(prog_donor)))
        add(rows, "donor_specific", [d0] * n, ["donor-specific state"] * n)
    if "low_quality" in kinds:
        base = _base_cells(a, rng, n)
        rows = X[base].toarray().astype(float)
        keep = rng.binomial(rows.astype(int), 0.15)        # most transcripts lost
        mt = [i for i, g in enumerate(a.var_names) if str(g).upper().startswith("MT-")]
        keep = keep.astype(float)
        if mt:
            keep[:, mt] = rows[:, mt] * 1.5 + rng.poisson(5, (n, len(mt)))
        add(keep, "low_quality", donors[base], ["damaged cells"] * n)
    if "known_normal" in kinds:
        base = _base_cells(a, rng, n)
        rows = X[base].toarray().astype(float)
        cil = _gene_idx(a, CILIATED)
        rows = rows * 0.4                                  # different cells, not a tweak of existing ones
        rows[:, cil] += rng.poisson(10, (n, len(cil)))
        add(np.round(rows), "known_normal", donors[base], ["ciliated-like"] * n)
    if "novel_control" in kinds:
        base = _base_cells(a, rng, n)
        rows = X[base].toarray().astype(float)
        rows[:, prog_novel] += rng.poisson(6, (n, len(prog_novel)))
        dd = rng.choice(np.unique(donors), n)                # spread across all donors
        add(rows, "novel_control", dd, ["novel rare state"] * n)

    extra = ad.AnnData(sp.vstack(new_rows).tocsr(), obs=pd.DataFrame(new_obs), var=a.var[[]])
    extra.obs_names = [f"trap_{i}" for i in range(extra.n_obs)]
    out = ad.concat([ad.AnnData(X, obs=a.obs[[donor_key, cell_type_key, "trap"]], var=a.var[[]]), extra])
    out.obs[donor_key] = out.obs[donor_key].astype(str)
    out.uns["trap_donor_key"] = donor_key
    return out


EXPECTED = {"doublets": "doublets", "donor_specific": "donor_specific", "low_quality": "low_quality",
            "known_normal": "known_normal_type", "novel_control": "candidate"}


def score_traps(adata, verdicts: dict, cluster_key: str = "leiden") -> pd.DataFrame:
    """For each planted trap: the cluster holding most of its cells, that cluster's purity, and
    whether rare_cluster_check's verdict matches the trap kind."""
    rows = []
    lab = adata.obs[cluster_key].astype(str)
    for kind in [k for k in adata.obs["trap"].unique() if k != "none"]:
        m = (adata.obs["trap"] == kind).values
        cl = lab[m].value_counts().index[0]
        in_cl = (lab == cl).values
        purity = float((adata.obs["trap"].values[in_cl] == kind).mean())
        recall = float((lab[m] == cl).mean())
        v = verdicts.get(cl, {})
        got = v.get("verdict", "not checked") if purity >= 0.5 else "not isolated"
        row = {"trap": kind, "cluster": cl, "trap_cells_in_cluster": round(recall, 2),
               "cluster_purity": round(purity, 2), "verdict": got,
               "expected": EXPECTED[kind], "caught": purity >= 0.5 and got == EXPECTED[kind]}
        if kind == "doublets" and "predicted_doublet" in adata.obs:
            # doublets often don't form their own cluster; per-cell detection doesn't depend on that
            pdbl = adata.obs["predicted_doublet"].astype(bool).values
            row["cell_level_recall"] = round(float(pdbl[m].mean()), 2)
            row["cell_level_false_pos"] = round(float(pdbl[adata.obs["trap"].values == "none"].mean()), 3)
        rows.append(row)
    return pd.DataFrame(rows)
