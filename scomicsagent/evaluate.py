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
    label_vocab: list[str] = field(default_factory=list)     # names the agents should use (optional)
    source: str = ""                                         # where the data came from

    def full_goal(self) -> str:
        if not self.label_vocab:
            return self.goal
        return (self.goal + "\nName cell types using exactly these labels where they apply "
                "(not every label must be present; use 'Unresolved' if none fits): "
                + "; ".join(self.label_vocab))

    @classmethod
    def from_json(cls, path: str | Path) -> "EvalCase":
        d = json.loads(Path(path).read_text())
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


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
_DROP = {"cell", "cells", "positive", "type", "alpha", "beta", "mature", "human", "of", "the"}
TOKEN_SYN = {  # common abbreviations, applied word by word
    "mono": "monocyte", "monos": "monocyte", "mo": "monocyte", "macro": "macrophage", "mac": "macrophage",
    "mphi": "macrophage", "dc": "dendritic", "dcs": "dendritic", "cdc": "dendritic", "mk": "megakaryocyte",
    "mega": "megakaryocyte", "plt": "megakaryocyte", "platelet": "megakaryocyte", "plasmablast": "plasma",
    "endo": "endothelial", "ec": "endothelial", "fib": "fibroblast", "fibro": "fibroblast",
    "epi": "epithelial", "neut": "neutrophil", "baso": "basophil", "eos": "eosinophil",
    "treg": "regulatory t", "tregs": "regulatory t", "nkt": "nk t", "ilc": "innate lymphoid",
}


def _norm(s: str) -> str:
    """'CD14+ Monocytes' -> 'cd14 monocyte', 'CD4 T cells' -> 'cd4 t', 'Platelet' -> 'megakaryocyte'."""
    import re as _re
    x = s.lower().replace("+", " ").replace("_", " ").replace("-", " ").replace("/", " ")
    x = _re.sub(r"[^a-z0-9 ]", " ", x)
    words = [w[:-1] if len(w) > 3 and w.endswith("s") else w for w in x.split() if w not in _DROP]
    words = [TOKEN_SYN.get(w, w) for w in words]
    x = " ".join(" ".join(words).split())
    return SYNONYMS.get(x, x)


def map_labels(pred: pd.Series, truth_names: set[str], label_map: dict[str, str]) -> pd.Series:
    """Map agent labels onto published names.

    Order: explicit label_map; normalized exact match; then token containment: the
    published name whose tokens are all present in the agent label, preferring the one
    with the most tokens ('Memory CD4 T' -> 'CD4 T cells', 'CD14+ classical monocyte' ->
    'CD14+ Monocytes'). Ties between different published names stay unmatched, as do
    'Unresolved' calls. Unmatched labels are scored wrong and reported.
    """
    lookup = {_norm(t): t for t in truth_names}
    toks = {k: set(k.split()) for k in lookup}

    def f(x: str) -> str:
        if x in label_map:
            return label_map[x]
        if x.startswith("Unresolved"):
            return x
        n = _norm(x)
        if n in lookup:
            return lookup[n]
        pt = set(n.split())
        hits = [(len(t), k) for k, t in toks.items() if t and t <= pt]
        if not hits:
            return x
        best = max(h[0] for h in hits)
        top = {k for size, k in hits if size == best}
        return lookup[top.pop()] if len(top) == 1 else x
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
    if pred_key not in adata.obs:
        # a run that produced no labels failed the task; score it 0 rather than dropping it
        out["label_accuracy"] = 0.0
        out["macro_f1"] = 0.0
        out["error"] = "no cell_type labels in output"
        return out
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
        try:
            res = orch.run(case.data_path, case.full_goal(), allowed_labels=case.label_vocab or None)
        except TypeError:  # orchestrators without allowed_labels (e.g. test doubles)
            res = orch.run(case.data_path, case.full_goal())
        out_file = out_dir / "processed.h5ad"
        if out_file.exists():
            processed = ad.read_h5ad(out_file)
            s = score(processed, truth, label_map=case.label_map, n_published=len(truth))
        else:
            s = {"error": "run produced no processed.h5ad", "n_published_cells": len(truth)}
        row = {"case": case.name, "modality": case.modality, "approved": res.approved,
               "review_rounds": len(res.reviews),
               "tokens": sum(res.tokens.get(k, 0) for k in ("input", "output", "cache_read", "cache_write")),
               "cache_read_tokens": res.tokens.get("cache_read", 0),
               "input_tokens": res.tokens.get("input", 0),
               "output_tokens": res.tokens.get("output", 0)} | s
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


# --------------------------------------------------------------------------- repeats + cost

PRICES = {  # USD per million tokens: (input, output, cache read, 5-min cache write). Update if pricing changes.
    "claude-sonnet-5-5": (2.0, 10.0, 0.10, 2.50),
    "claude-opus-5-5": (4.0, 20.0, 0.20, 5.00),
    "claude-haiku-5-5": (1.0, 5.0, 0.05, 1.25),
}


def trace_cost(trace_path: str | Path, models: dict[str, str]) -> dict:
    """Cost of one run from its trace. models maps agent name -> model id ('default' for the rest)."""
    tok: dict[str, list[int]] = {}
    for line in Path(trace_path).read_text().splitlines():
        ev = json.loads(line)
        if ev.get("kind") != "usage":
            continue
        t = tok.setdefault(ev["agent"], [0, 0, 0, 0])
        t[0] += ev.get("input_tokens", 0)
        t[1] += ev.get("output_tokens", 0)
        t[2] += ev.get("cache_read_tokens", 0)
        t[3] += ev.get("cache_write_tokens", 0)
    usd, unpriced = 0.0, set()
    for agent, (i, o, cr, cw) in tok.items():
        m = models.get(agent, models.get("default", ""))
        if m in PRICES:
            pi, po, pcr, pcw = PRICES[m]
            usd += (i * pi + o * po + cr * pcr + cw * pcw) / 1e6
        elif i or o or cr or cw:
            unpriced.add(m or "?")
    return {"usd": round(usd, 4), "by_agent": tok, "unpriced_models": sorted(unpriced)}


def run_repeats(case: EvalCase, setups: dict, n: int, out_root: str | Path,
                budget_usd: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run each setup n times on one case.

    setups: {name: (make_orchestrator(out_dir) -> Orchestrator, {agent: model_id, 'default': model_id})}
    Returns (per-run rows, summary with mean/sd/min/max per setup). Stops early if the
    cumulative cost passes budget_usd.
    """
    out_root = Path(out_root)
    rows, spent = [], 0.0
    for rep in range(1, n + 1):
        for name, (make, models) in setups.items():
            if budget_usd is not None and spent >= budget_usd:
                print(f"Budget ${budget_usd} reached (${spent:.2f} spent); stopping.")
                break
            d = out_root / name / f"rep{rep}"
            df = run_benchmark([case], make, d)
            row = df.iloc[0].to_dict()
            trace = d / case.name / "trace.jsonl"
            cost = trace_cost(trace, models) if trace.exists() else {"usd": 0.0}
            spent += cost["usd"]
            row |= {"setup": name, "rep": rep, "usd": cost["usd"]}
            rows.append(row)
            print(f"[{name} rep{rep}] approved={row.get('approved')} acc={row.get('label_accuracy')} "
                  f"f1={row.get('macro_f1')} ari={row.get('ari')} ${cost['usd']:.3f}  (total ${spent:.2f})")
    runs = pd.DataFrame(rows)
    summ = summarize(runs, out_root)
    return runs, summ


def summarize(runs: pd.DataFrame, out_root: str | Path) -> pd.DataFrame:
    metrics = [c for c in ["label_accuracy", "macro_f1", "ari", "nmi", "retention", "review_rounds",
                           "tokens", "usd"] if c in runs]
    summ = runs.groupby("setup")[metrics].agg(["mean", "std", "min", "max"]).round(3)
    summ[("approved", "rate")] = (runs.groupby("setup")["approved"].mean().round(2)
                                  if "approved" in runs else float("nan"))
    summ[("runs", "n")] = runs.groupby("setup").size()
    out_root.mkdir(parents=True, exist_ok=True)
    flat = runs.copy()
    if "unmapped_pred_labels" in flat:
        flat["unmapped_pred_labels"] = flat["unmapped_pred_labels"].apply(
            lambda v: "; ".join(v) if isinstance(v, list) else "")
    flat.drop(columns=[c for c in ["per_class_recall"] if c in flat]).to_csv(out_root / "runs.csv", index=False)
    summ.to_csv(out_root / "summary.csv")
    def cost(name):
        if ("usd", "mean") not in summ.columns or pd.isna(summ.loc[name, ("usd", "mean")]):
            return "–"
        return f"${summ.loc[name, ('usd', 'mean')]:.2f}"
    lines = ["| Setup | n | Approved | Accuracy | Macro-F1 | ARI | Cost/run |", "|---|---|---|---|---|---|---|"]
    for name in summ.index:
        g = lambda m: (f"{summ.loc[name, (m, 'mean')]:.3f} ± {0 if pd.isna(summ.loc[name, (m, 'std')]) else summ.loc[name, (m, 'std')]:.3f}"
                       if (m, "mean") in summ.columns else "–")
        lines.append(f"| {name} | {int(summ.loc[name, ('runs', 'n')])} | {summ.loc[name, ('approved', 'rate')]:.0%} | "
                     f"{g('label_accuracy')} | {g('macro_f1')} | {g('ari')} | {cost(name)} |")
    (out_root / "summary.md").write_text("\n".join(lines) + "\n")
    return summ


SETUP_MODELS = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5"}


def models_for_setup(name: str) -> dict:
    """'sonnet+opus' -> {'default': sonnet, 'reviewer': opus} (names as used by run_repeats.py)."""
    name = name.split("@")[0].split("~")[0]  # 'opus@best3', 'opus~scorecard' -> 'opus'
    main, _, rev = name.partition("+")
    m = {"default": SETUP_MODELS.get(main, main)}
    if rev:
        m["reviewer"] = SETUP_MODELS.get(rev, rev)
    return m


def rescore_repeats(out_root: str | Path, case: EvalCase) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Re-score every run under out_root/<setup>/rep*/ (e.g. after a scoring fix) and
    rebuild runs.csv / summary.md. Costs and approval come from the original runs."""
    out_root = Path(out_root)
    old = pd.read_csv(out_root / "runs.csv") if (out_root / "runs.csv").exists() else None
    rows = []
    for run_dir in sorted(out_root.glob(f"*/rep*/{case.name}")):
        setup, rep = run_dir.parent.parent.name, int(run_dir.parent.name[3:])
        if not (run_dir / "processed.h5ad").exists():
            continue
        s = rescore(run_dir, case)
        row = {"setup": setup, "rep": rep} | s
        if (run_dir / "trace.jsonl").exists():  # cost from the run's own token log
            row["usd"] = trace_cost(run_dir / "trace.jsonl", models_for_setup(setup))["usd"]
        if old is not None:
            m = old[(old.setup == setup) & (old.rep == rep)]
            if len(m):
                for k in ("approved", "review_rounds", "tokens"):
                    if k in m:
                        row[k] = m.iloc[0][k]
        rows.append(row)
    runs = pd.DataFrame(rows)
    flat = runs.copy()
    if "unmapped_pred_labels" in flat:
        flat["unmapped_pred_labels"] = flat["unmapped_pred_labels"].apply(
            lambda v: "; ".join(v) if isinstance(v, list) else "")
    flat.drop(columns=[c for c in ["per_class_recall"] if c in flat]).to_csv(out_root / "runs.csv", index=False)
    return runs, summarize(runs, out_root)
