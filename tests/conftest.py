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


def make_two_donor(n_per_type=200, seed=1) -> ad.AnnData:
    """Two donors; donor B has a strong technical shift on a block of genes, so without
    correction each cell type splits into two donor-specific clusters."""
    a1 = make_pbmc_like(n_per_type, seed=seed)
    a2 = make_pbmc_like(n_per_type, seed=seed + 1)
    a1 = a1[a1.obs.truth != "junk"].copy()
    a2 = a2[a2.obs.truth != "junk"].copy()
    rng = np.random.default_rng(seed)
    X2 = a2.X.toarray()
    block = rng.choice(np.arange(30, X2.shape[1]), 120, replace=False)
    X2[:, block] = rng.poisson(X2[:, block] * 2.2 + 0.5)  # partial donor effect, like real data
    a2.X = sp.csr_matrix(X2.astype(np.float32))
    a1.obs["donor_id"], a2.obs["donor_id"] = "A", "B"
    a2.obs_names = [f"b{i}" for i in range(a2.n_obs)]
    return ad.concat([a1, a2])


SEN_SIGNATURE = [f"SIG{i}" for i in range(40)] + ["CDKN1A", "CDKN2A"]


def make_senescence_data(confounded: bool = False, n_per_sample=600, seed=0) -> ad.AnnData:
    """Annotated counts with hidden senescent cells.

    Real (confounded=False): senescent cells are 15% of old and 3% of young samples; they express
    the signature, CDK inhibitors and SASP genes that are NOT in the signature, and cycle less.
    Trap (confounded=True): 'signature-high' cells are low-quality cells (few genes, high mito)
    with no SASP and no age link: validation must reject them.
    """
    rng = np.random.default_rng(seed)
    sig = [f"SIG{i}" for i in range(40)]
    sasp = ["IL6", "CXCL1", "CCL2", "SERPINE1", "MMP3", "GDF15", "IGFBP7"]
    prolif = ["MKI67", "TOP2A", "PCNA", "MCM2"]
    types = {"Hepatocyte": ["ALB", "APOA1", "TF"], "Kupffer": ["CD5L", "MARCO", "VSIG4"], "Endothelial": ["STAB2", "CLEC4G", "VWF"]}
    markers = [g for gs in types.values() for g in gs]
    mt = [f"MT-{x}" for x in ["CO1", "CO2", "ND1", "ND2", "ATP6"]]
    filler = [f"GENE{i}" for i in range(400)]
    genes = sig + ["CDKN1A", "CDKN2A", "CDKN1B"] + sasp + prolif + markers + mt + filler
    gi = {g: i for i, g in enumerate(genes)}
    base = rng.gamma(0.6, 1.0, len(genes))
    rows, obs = [], []
    for sample in ["young_1", "young_2", "old_1", "old_2"]:
        old = sample.startswith("old")
        for _ in range(n_per_sample):
            ct = rng.choice(list(types), p=[0.5, 0.3, 0.2])
            mu = base.copy()
            for g in types[ct]:
                mu[gi[g]] = 10
            for g in mt:
                mu[gi[g]] = 2
            for g in prolif:
                mu[gi[g]] = 0.8
            truth = False
            if not confounded:
                truth = rng.random() < (0.15 if old else 0.03)
                if truth:
                    for g in sig:
                        mu[gi[g]] += 1.8
                    for g in ["CDKN1A", "CDKN2A"]:
                        mu[gi[g]] += 3
                    for g in sasp:
                        mu[gi[g]] += 3
                    for g in prolif:
                        mu[gi[g]] = 0.1
            else:
                truth = rng.random() < 0.08
                if truth:  # low-quality cells that happen to be signature/CDKI-high
                    mu *= 0.3
                    for g in sig:
                        mu[gi[g]] += 1.8
                    for g in ["CDKN1A", "CDKN2A"]:
                        mu[gi[g]] += 3
                    for g in mt:
                        mu[gi[g]] = 12
            rows.append(rng.poisson(mu * rng.lognormal(0, 0.25)))
            obs.append({"cell_type": ct, "sample": sample, "age_group": "old" if old else "young",
                        "sen_truth": truth})
    X = sp.csr_matrix(np.vstack(rows).astype(np.float32))
    o = pd.DataFrame(obs, index=[f"s{i}" for i in range(len(obs))])
    return ad.AnnData(X, obs=o, var=pd.DataFrame(index=genes))
