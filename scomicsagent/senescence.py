"""SenLearner as agent tools: find senescent cells per cell type, and validate the calls with
evidence the training labels cannot contain.

Wraps SenLearner (github.com/sainathmamde/SenLearner) rather than reimplementing it.

The central trap: SenLearner's training labels come from a senescence signature score, and the
classifier then learns from expression that includes those signature genes. Cross-validated
ROC-AUC near 1.0 therefore shows the model can relearn its own labels, not that the cells are
senescent. Calls are only accepted on independent evidence (sen_validate):
  - age association      more calls in old than young samples, where age is known
  - held-out genes       SASP / arrest genes NOT in the signature are higher in called cells
  - per-sample spread    calls are not concentrated in one sample
  - QC confound          called cells are not just low-quality cells (high mito, few genes)
  - proliferation        called cells are not cycling (senescence is a growth arrest)
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from .tools import ToolError, Workspace, _r, registry

# Canonical held-out senescence genes (SASP factors and arrest markers), human symbols; mouse
# symbols are derived by capitalisation. Any gene also in the signature is dropped before use,
# so the check stays independent of the labels. Override with heldout_genes.
DEFAULT_HELDOUT = ["IL6", "CXCL1", "CCL2", "SERPINE1", "MMP3", "IL1B", "IGFBP7", "GDF15", "TIMP1", "CDKN1A"]
PROLIFERATION = ["MKI67", "TOP2A", "PCNA", "MCM2"]


def _species_case(genes, var_names) -> list[str]:
    """Return genes in whichever case the data uses (human upper vs mouse capitalised)."""
    vs = set(var_names)
    out = []
    for g in genes:
        for cand in (g, g.upper(), g.capitalize(), g[:1].upper() + g[1:].lower()):
            if cand in vs:
                out.append(cand)
                break
    return list(dict.fromkeys(out))


def _need(ws: Workspace):
    if ws.adata is None:
        raise ToolError("No dataset loaded.")
    if "lognorm" not in ws.adata.layers:
        raise ToolError("Run normalize_hvg first (SenLearner needs log-normalised expression).")


def _cfg(ws: Workspace) -> dict:
    return ws.adata.uns.setdefault("senlearner_cfg", {})


@registry.register(
    "Senescence step 1: score each cell for a senescence signature within its cell type and derive "
    "SenLearner training labels (senescent = top fraction AND >= 1 CDK inhibitor expressed; "
    "non-senescent = bottom fraction within each sample). Returns label counts per cell type and "
    "which cell types have enough labelled cells to train.",
    {"signature_genes": "Senescence signature genes (list). Use the task's signature if given.",
     "cell_type_key": "obs column with cell types", "sample_key": "obs column with sample identity",
     "top_frac": "Top score fraction labelled senescent (default 0.10)",
     "bottom_frac": "Bottom fraction per sample labelled non-senescent (default 0.30)",
     "cdki_min_expr": "Log-expression a CDK inhibitor must exceed (default 0.5)",
     "min_class_size": "Minimum labelled cells per class to train a cell type (default 20)"},
    modality="rna", requires=["normalize_hvg"])
def sen_label(ws: Workspace, signature_genes: list, cell_type_key: str, sample_key: str,
              top_frac: float = 0.10, bottom_frac: float = 0.30, cdki_min_expr: float = 0.5,
              min_class_size: int = 20) -> dict:
    from senlearner import labeling
    _need(ws)
    ad = ws.adata
    for k in (cell_type_key, sample_key):
        if k not in ad.obs:
            raise ToolError(f"'{k}' not in obs. Columns: {list(ad.obs.columns)[:25]}")
    sig = _species_case(signature_genes, ad.var_names)
    if len(sig) < 5:
        raise ToolError(f"Only {len(sig)} signature genes found in the data; check species/symbols.")
    cdki = _species_case(labeling.DEFAULT_CDKI_GENES, ad.var_names)
    prolif = _species_case(labeling.DEFAULT_PROLIFERATION_GENES, ad.var_names)
    if not cdki:
        raise ToolError("No CDK inhibitor genes (CDKN1A/B/C, CDKN2A-D) found in the data.")
    X_backup = ad.X
    ad.X = ad.layers["lognorm"]
    try:
        labeling.score_signature(ad, sig, cell_type_key, exclude_genes=prolif, random_state=0)
        labeling.label_cells(ad, cell_type_key, sample_key, top_frac=top_frac, bottom_frac=bottom_frac,
                             cdki_genes=cdki, cdki_min_expr=cdki_min_expr)
    finally:
        ad.X = X_backup
    _cfg(ws).update({"signature": sig, "cell_type_key": cell_type_key, "sample_key": sample_key,
                     "top_frac": top_frac, "bottom_frac": bottom_frac, "cdki_min_expr": cdki_min_expr,
                     "min_class_size": min_class_size, "cdki": cdki, "prolif_excluded": prolif})
    tab = pd.crosstab(ad.obs[cell_type_key], ad.obs["senlearner_label"])
    per = {}
    trainable = []
    for ct, row in tab.iterrows():
        s, n = int(row.get("senescent", 0)), int(row.get("non_senescent", 0))
        per[str(ct)] = {"senescent": s, "non_senescent": n, "unlabeled": int(row.get("unlabeled", 0))}
        if min(s, n) >= min_class_size:
            trainable.append(str(ct))
    return {"signature_genes_used": len(sig), "cdki_genes": cdki, "labels_per_cell_type": per,
            "trainable_cell_types": trainable,
            "skipped": [c for c in per if c not in trainable]}


@registry.register(
    "Senescence step 2: train SenLearner (L1 logistic regression, stratified CV) in each trainable "
    "cell type and score every cell: probability and call per cell. NOTE: CV ROC-AUC is high by "
    "construction (labels come from the signature the model learns from) and is NOT validation; "
    "run sen_validate.",
    {"cell_types": "Cell types to train (default: all trainable ones from sen_label)",
     "exclude_signature_from_features": "Train without the signature genes, so the model must find "
                                        "other genes that separate the labelled groups (default true)"},
    modality="rna", requires=["sen_label"])
def sen_train(ws: Workspace, cell_types: list | None = None, exclude_signature_from_features: bool = True) -> dict:
    from senlearner import SenLearner
    _need(ws)
    ad, cfg = ws.adata, _cfg(ws)
    excl = list(cfg.get("signature", [])) if exclude_signature_from_features else []
    sl = SenLearner(signature_genes=cfg["signature"], cell_type_key=cfg["cell_type_key"],
                    sample_key=cfg["sample_key"], top_frac=cfg["top_frac"], bottom_frac=cfg["bottom_frac"],
                    cdki_genes=cfg["cdki"], cdki_min_expr=cfg["cdki_min_expr"],
                    exclude_signature_genes=cfg["prolif_excluded"],
                    exclude_feature_genes=excl + list(cfg["cdki"]),
                    min_class_size=cfg["min_class_size"])
    X_backup = ad.X
    ad.X = ad.layers["lognorm"]
    try:
        import contextlib, io
        with contextlib.redirect_stdout(io.StringIO()):
            sl.fit_predict(ad, cell_types=cell_types)
    finally:
        ad.X = X_backup
    summ = sl.summary()
    if summ.empty:
        raise ToolError("No cell type had enough labelled cells to train; lower min_class_size or check labels.")
    ws.adata.uns["senlearner_models"] = {r.cell_type: {"threshold": r.threshold,
                                                       "top_genes": r.coefficients.head(15).gene.tolist(),
                                                       "top_coefs": [float(c) for c in r.coefficients.head(15).coef]}
                                         for r in sl.results_.values()}
    ws._senlearner = sl  # kept in memory for sen_explain
    ct_key = cfg["cell_type_key"]
    calls = ad.obs.groupby(ct_key, observed=True)["senlearner_senescent"].mean()
    per = {r.cell_type: {"cv_roc_auc": _r(r.roc_auc_mean), "cv_f1": _r(r.f1_mean),
                         "n_genes_selected": int(r.n_genes_selected_by_L1), "threshold": _r(r.threshold),
                         "frac_called": _r(calls.get(r.cell_type, np.nan))}
           for r in summ.itertuples()}
    cfg["features_exclude_signature"] = bool(exclude_signature_from_features)
    return {"per_cell_type": per, "n_called": int(ad.obs["senlearner_senescent"].sum()),
            "caution": "High CV ROC-AUC is expected by construction and is not evidence of senescence. "
                       "Accept calls only on sen_validate."}


@registry.register(
    "Top genes behind SenLearner's calls in one cell type (non-zero L1 coefficients), and how many "
    "of them are signature or CDK-inhibitor genes (a model that only re-learns the signature adds "
    "little beyond the score).",
    {"cell_type": "Cell type to explain", "top_n": "Genes to report (default 15)"},
    modality="rna", requires=["sen_train"])
def sen_explain(ws: Workspace, cell_type: str, top_n: int = 15) -> dict:
    models = ws.adata.uns.get("senlearner_models", {})
    if cell_type not in models:
        raise ToolError(f"No trained model for '{cell_type}'. Trained: {list(models)}")
    m = models[cell_type]
    sig = set(_cfg(ws).get("signature", [])) | set(_cfg(ws).get("cdki", []))
    genes = m["top_genes"][:top_n]
    return {"cell_type": cell_type, "top_genes": [f"{g} ({c:+.2f})" for g, c in zip(genes, m["top_coefs"])],
            "share_signature_genes": _r(np.mean([g in sig for g in genes])) if genes else None,
            "threshold": _r(m["threshold"])}


def _score(ad, genes, name):
    import scanpy as sc
    tmp = ad.copy()
    tmp.X = tmp.layers["lognorm"]
    sc.tl.score_genes(tmp, genes, score_name=name, random_state=0, use_raw=False)
    return tmp.obs[name].values


def _cohen_d(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    if len(a) < 3 or len(b) < 3:
        return np.nan
    s = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
    return float((a.mean() - b.mean()) / s) if s > 0 else 0.0


def _old_mask(values: pd.Series):
    """Old vs young from an age column: numeric -> above median; text -> contains 'old'/'aged'."""
    v = values
    if pd.api.types.is_numeric_dtype(v):
        return (v > v.median()).values, "above median age"
    s = v.astype(str).str.lower()
    old = s.str.contains("old|aged|elder")
    young = s.str.contains("young|juven")
    if old.any() and young.any():
        return old.values, "labelled old/aged vs young"
    return None, "could not tell old from young"


@registry.register(
    "Validate senescence calls with evidence the training labels cannot contain: age association "
    "(old vs young), held-out SASP/arrest genes not in the signature, per-sample spread, QC confound "
    "(mito %, genes detected) and proliferation. Returns pass / fail / not_tested per check and a "
    "list of blocking failures. Calls should only be accepted if no check fails.",
    {"age_key": "obs column with age or age group (optional but strongly recommended)",
     "heldout_genes": "Genes to use as independent evidence (default: canonical SASP/arrest genes, "
                      "minus any in the signature)",
     "min_effect": "Minimum Cohen's d for the held-out-gene and QC checks (default 0.2)"},
    modality="rna", requires=["sen_train"])
def sen_validate(ws: Workspace, age_key: str = "", heldout_genes: list | None = None,
                 min_effect: float = 0.2) -> dict:
    from scipy.stats import fisher_exact, mannwhitneyu
    ad, cfg = ws.adata, _cfg(ws)
    ct_key, sample_key = cfg["cell_type_key"], cfg["sample_key"]
    called = ad.obs["senlearner_senescent"].astype(bool).values
    if called.sum() < 10:
        raise ToolError(f"Only {int(called.sum())} cells called senescent; too few to validate.")
    checks, blocking = {}, []
    trained = list(ad.uns.get("senlearner_models", {}))
    in_trained = ad.obs[ct_key].astype(str).isin(trained).values

    # 1. held-out genes
    sig = set(cfg.get("signature", []))
    held = [g for g in _species_case(heldout_genes or DEFAULT_HELDOUT, ad.var_names) if g not in sig]
    if len(held) >= 3:
        hs = _score(ad, held, "_heldout")
        per = {}
        for ct in trained:
            m = (ad.obs[ct_key].astype(str) == ct).values
            a, b = hs[m & called], hs[m & ~called]
            d = _cohen_d(a, b)
            p = mannwhitneyu(a, b, alternative="greater").pvalue if len(a) >= 3 and len(b) >= 3 else np.nan
            per[ct] = {"cohen_d": _r(d) if not np.isnan(d) else None, "p": float(f"{p:.2g}") if not np.isnan(p) else None}
        ok = [v["cohen_d"] is not None and v["cohen_d"] >= min_effect and (v["p"] or 1) < 0.05 for v in per.values()]
        status = "pass" if sum(ok) >= max(1, int(np.ceil(len(ok) / 2))) else "fail"
        checks["heldout_genes"] = {"status": status, "genes": held, "per_cell_type": per}
        if status == "fail":
            blocking.append("held-out SASP/arrest genes are not higher in called cells in most cell types")
    else:
        checks["heldout_genes"] = {"status": "not_tested", "reason": "fewer than 3 held-out genes in data"}

    # 2. age association
    if age_key and age_key in ad.obs:
        old, how = _old_mask(ad.obs[age_key])
        if old is None:
            checks["age_association"] = {"status": "not_tested", "reason": how}
        else:
            per = {}
            for ct in trained:
                m = (ad.obs[ct_key].astype(str) == ct).values
                o, y = m & old, m & ~old
                if o.sum() < 10 or y.sum() < 10:
                    continue
                tab = [[int((o & called).sum()), int((o & ~called).sum())], [int((y & called).sum()), int((y & ~called).sum())]]
                _, p = fisher_exact(tab, alternative="greater")
                per[ct] = {"frac_old": _r(called[o].mean()), "frac_young": _r(called[y].mean()), "p": float(f"{p:.2g}")}
            # direction alone is not evidence: noise passes it half the time; require p < 0.05
            ups = [v["frac_old"] > v["frac_young"] and v["p"] < 0.05 for v in per.values()]
            status = "pass" if per and sum(ups) >= max(1, int(np.ceil(len(ups) / 2))) else ("fail" if per else "not_tested")
            checks["age_association"] = {"status": status, "split": how, "per_cell_type": per}
            if status == "fail":
                blocking.append("calls are not significantly more frequent in old than young samples in most cell types")
    else:
        checks["age_association"] = {"status": "not_tested", "reason": "no age_key given"}

    # 3. per-sample spread
    samp = ad.obs[sample_key].astype(str)
    n_s = samp.nunique()
    share_calls = samp[called].value_counts(normalize=True)
    share_cells = samp.value_counts(normalize=True)
    top = share_calls.index[0]
    ratio = share_calls.iloc[0] / share_cells[top]
    status = "fail" if (n_s >= 3 and share_calls.iloc[0] > 0.5 and ratio > 2) else "pass"
    checks["sample_spread"] = {"status": status, "top_sample": top, "share_of_calls": _r(share_calls.iloc[0]),
                               "share_of_cells": _r(share_cells[top]), "n_samples": int(n_s)}
    if status == "fail":
        blocking.append(f"{share_calls.iloc[0]:.0%} of calls come from one sample ({top})")

    # 4. QC confound
    qc = {}
    for col, bad_dir in (("pct_counts_mt", +1), ("n_genes_by_counts", -1)):
        if col in ad.obs:
            d = _cohen_d(ad.obs[col].values[called & in_trained], ad.obs[col].values[~called & in_trained])
            qc[col] = _r(d) if not np.isnan(d) else None
    conf = [c for c, d in qc.items() if d is not None and
            ((c == "pct_counts_mt" and d > 0.5) or (c == "n_genes_by_counts" and d < -0.5))]
    checks["qc_confound"] = {"status": "fail" if conf else ("pass" if qc else "not_tested"), "cohen_d": qc}
    if conf:
        blocking.append(f"called cells look like low-quality cells ({', '.join(conf)})")

    # 5. proliferation
    pg = _species_case(PROLIFERATION, ad.var_names)
    if pg:
        L = ad.layers["lognorm"]
        cols = [ad.var_names.get_loc(g) for g in pg]
        sub = L[:, cols]
        expr = np.asarray((sub > 0).sum(1)).ravel() > 0
        f_c, f_n = expr[called & in_trained].mean(), expr[~called & in_trained].mean()
        status = "fail" if f_c > max(1.5 * f_n, f_n + 0.1) else "pass"
        checks["proliferation"] = {"status": status, "frac_cycling_called": _r(f_c), "frac_cycling_other": _r(f_n)}
        if status == "fail":
            blocking.append("called cells are more often cycling than others (senescence is a growth arrest)")
    else:
        checks["proliferation"] = {"status": "not_tested", "reason": "no proliferation genes in data"}

    tested = [k for k, v in checks.items() if v["status"] != "not_tested"]
    ad.uns["senescence_validation"] = json.dumps({"checks": checks, "blocking": blocking})
    return {"checks": checks, "blocking": blocking, "n_checks_tested": len(tested),
            "recommended_verdict": "approve" if not blocking and len(tested) >= 3 else "revise",
            "note": "approve needs no failing check and at least 3 checks actually tested"}


def score_senescence(adata, truth: pd.Series) -> dict:
    """Compare calls/probabilities with published senescence calls (bool per barcode)."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    common = adata.obs_names.intersection(truth.index)
    if not len(common) or "senlearner_senescent" not in adata.obs:
        return {"error": "no overlap or no calls"}
    t = truth.loc[common].astype(bool).values
    c = adata.obs.loc[common, "senlearner_senescent"].astype(bool).values
    p = adata.obs.loc[common, "senlearner_prob"].astype(float).fillna(0).values
    out = {"n": int(len(common)), "frac_true": _r(t.mean()), "frac_called": _r(c.mean()),
           "precision": _r(precision_score(t, c, zero_division=0)), "recall": _r(recall_score(t, c, zero_division=0)),
           "f1": _r(f1_score(t, c, zero_division=0))}
    if 0 < t.mean() < 1:
        out["auroc_prob"] = _r(roc_auc_score(t, p))
    return out
