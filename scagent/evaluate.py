"""Eval harness: score an agent run against a published annotation.

An `EvalCase` pairs a dataset with its answer key, which is either an obs column
already in the file or a CSV of barcode,label. Scoring works for any modality
because it only compares cell-level labels:

- cluster agreement with the published labels (ARI, NMI)
- label accuracy and macro-F1 after mapping agent names onto published names
- cell retention (what fraction of published cells survived the agent's QC)

`run_benchmark` runs the full multi-agent workflow on each case and returns
one row of scores per case, plus the review verdicts and token cost.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd


@dataclass
class EvalCase:
    name: str
    data_path: str
    goal: str
    modality: str = "rna"
    truth_key: str | None = None          # obs column holding published labels, or...
    labels_csv: str | None = None         # ...CSV with columns barcode,label
    label_map: dict[str, str] = field(default_factory=dict)  # agent label -> published label
    ignore_labels: list[str] = field(default_factory=list)   # published labels to drop (e.g. doublets)


def load_truth(case: EvalCase, obs_names: pd.Index, obs: pd.DataFrame | None = None) -> pd.Series:
    if case.labels_csv:
        df = pd.read_csv(case.labels_csv)
        bc, lab = df.columns[:2]
        truth = df.set_index(bc)[lab].astype(str)
    elif case.truth_key and obs is not None and case.truth_key in obs:
        truth = obs[case.truth_key].astype(str)
    else:
        raise ValueError(f"{case.name}: give truth_key (present in obs) or labels_csv")
    truth = truth[~truth.isin(case.ignore_labels)]
    return truth


SYNONYMS = {
    "platelet": "megakaryocyte", "plt": "megakaryocyte", "mk": "megakaryocyte",
    "dc": "dendritic", "cdc": "dendritic", "mono": "monocyte",
    "classical monocyte": "cd14 monocyte", "non classical monocyte": "fcgr3a monocyte",
    "nonclassical monocyte": "fcgr3a monocyte", "cd16 monocyte": "fcgr3a monocyte",
    "natural killer": "nk", "t": "t", "cd4": "cd4 t", "cd8": "cd8 t",
}
_DROP = {"cell", "cells", "positive", "type"}


def _norm(s: str) -> str:
    """'CD14+ Monocytes' -> 'cd14 monocyte', 'CD4 T cells' -> 'cd4 t', 'Platelet' -> 'megakaryocyte'."""
    import re as _re
    x = s.lower().replace("+", " ").replace("_", " ").replace("-", " ").replace("/", " ")
    x = _re.sub(r"[^a-z0-9 ]", " ", x)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in x.split() if w not in _DROP]
    x = " ".join(words)
    return SYNONYMS.get(x, x)


def map_labels(pred: pd.Series, truth_names: set[str], label_map: dict[str, str]) -> pd.Series:
    """Explicit map, then normalized exact match, then longest normalized prefix
    ('CD4 T naive' -> 'CD4 T cells'). Unmatched labels are kept as-is (scored wrong)."""
    lookup = {_norm(t): t for t in truth_names}
    keys = sorted(lookup, key=len, reverse=True)

    def f(x: str) -> str:
        if x in label_map:
            return label_map[x]
        if x.startswith("Unresolved"):
            return x
        n = _norm(x)
        if n in lookup:
            return lookup[n]
        for k in keys:
            if n.startswith(k + " "):
                return lookup[k]
        return x
    return pred.astype(str).map(f)


def score(adata, truth: pd.Series, pred_key: str = "cell_type", cluster_key: str = "leiden",
          label_map: dict[str, str] | None = None, n_published: int | None = None) -> dict:
    from sklearn.metrics import adjusted_rand_score, f1_score, normalized_mutual_info_score

    common = adata.obs_names.intersection(truth.index)
    n_published = n_published or len(truth)
    out = {"n_published_cells": int(n_published), "n_scored_cells": int(len(common)),
           "retention": round(len(common) / max(n_published, 1), 3)}
    if len(common) == 0:
        return out | {"error": "no overlapping barcodes"}
    t = truth.loc[common]
    if cluster_key in adata.obs:
        c = adata.obs.loc[common, cluster_key].astype(str)
        out["ari"] = round(adjusted_rand_score(t, c), 3)
        out["nmi"] = round(normalized_mutual_info_score(t, c), 3)
    if pred_key in adata.obs:
        p = map_labels(adata.obs.loc[common, pred_key], set(t.unique()), label_map or {})
        out["label_accuracy"] = round(float((p.values == t.values).mean()), 3)
        truth_set = set(t.unique())
        unmapped = sorted({str(x) for x in p.unique() if x not in truth_set})
        if unmapped:
            out["unmapped_pred_labels"] = unmapped
        out["macro_f1"] = round(float(f1_score(t, p, average="macro", labels=sorted(t.unique()),
                                               zero_division=0)), 3)
        per = {}
        for lab in sorted(t.unique()):
            m = t.values == lab
            per[lab] = round(float((p.values[m] == lab).mean()), 3)
        out["per_class_recall"] = per
    return out


def run_benchmark(cases: list[EvalCase], make_orchestrator, out_root: str | Path = "bench") -> pd.DataFrame:
    """make_orchestrator(out_dir) -> Orchestrator. Runs every case and writes scores.json."""
    import anndata as ad

    out_root = Path(out_root)
    rows = []
    for case in cases:
        out_dir = out_root / case.name
        raw = ad.read_h5ad(case.data_path, backed="r")
        truth = load_truth(case, raw.obs_names, raw.obs.to_memory() if hasattr(raw.obs, "to_memory") else raw.obs)
        raw.file.close()
        orch = make_orchestrator(out_dir)
        res = orch.run(case.data_path, case.goal)
        out_file = out_dir / "processed.h5ad"
        if out_file.exists():
            processed = ad.read_h5ad(out_file)
            s = score(processed, truth, label_map=case.label_map, n_published=len(truth))
        else:
            s = {"error": "run produced no processed.h5ad", "n_published_cells": len(truth)}
        row = {"case": case.name, "modality": case.modality, "approved": res.approved,
               "review_rounds": len(res.reviews),
               "tokens": res.tokens.get("input", 0) + res.tokens.get("output", 0)} | s
        rows.append(row)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "scores.json").write_text(json.dumps(row | {"case_spec": asdict(case)}, indent=2))
    df = pd.DataFrame(rows)
    out_root.mkdir(parents=True, exist_ok=True)
    df.drop(columns=[c for c in ["per_class_recall"] if c in df]).to_csv(out_root / "scores.csv", index=False)
    return df


def rescore(out_dir: str | Path, case: EvalCase) -> dict:
    """Re-score a finished run's processed.h5ad (e.g. after a scoring fix) without re-running agents."""
    import anndata as ad
    out_dir = Path(out_dir)
    processed = ad.read_h5ad(out_dir / "processed.h5ad")
    truth = load_truth(case, processed.obs_names, processed.obs)
    if case.labels_csv:
        n_pub = len(truth)
    else:
        n_pub = None
    s = score(processed, truth, label_map=case.label_map, n_published=n_pub)
    prev = out_dir / "scores.json"
    if prev.exists():
        old = json.loads(prev.read_text())
        s = {k: old[k] for k in ("case", "modality", "approved", "review_rounds", "tokens") if k in old} | s
    (out_dir / "scores.json").write_text(json.dumps(s, indent=2))
    return s
