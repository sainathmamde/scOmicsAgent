"""Failure taxonomy: detect known failure classes in finished runs from their traces.

Every detector reads only what a run leaves on disk (trace.jsonl, scores.json, reviews.json,
processed.h5ad), so counts are reproducible and new runs can be checked for regressions.
Detectors that use published labels (marked `needs_truth`) are diagnostics for benchmark
runs only; the rest work on any run.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


@dataclass
class Run:
    path: Path
    events: list[dict]
    scores: dict
    reviews: list[dict]
    adata: object | None
    vocab: list[str]
    truth: pd.Series | None

    def calls(self, name: str | None = None) -> list[dict]:
        return [e for e in self.events if e.get("kind") == "tool_call" and (name is None or e.get("name") == name)]

    def results(self, name: str | None = None) -> list[dict]:
        return [e for e in self.events if e.get("kind") == "tool_result" and (name is None or e.get("name") == name)]


@dataclass
class FailureClass:
    key: str
    description: str
    fix: str
    detect: Callable[[Run], str | None]   # returns evidence string if the failure is present
    needs_truth: bool = False


def _res_seq(run: Run) -> list[float]:
    return [float(c["input"].get("resolution", 1.0)) for c in run.calls("cluster")]


def _default_panel(run):
    n = sum(1 for c in run.calls("annotate") if not c["input"].get("marker_json"))
    return f"{n} annotate call(s) without a tissue panel" if n else None


def _walk_down(run):
    seq = _res_seq(run)
    if len(seq) >= 3 and seq[-1] < seq[0] and sum(b < a for a, b in zip(seq, seq[1:])) >= 2:
        return f"resolution {seq[0]} -> {seq[-1]} ({len(seq)} calls)"
    return None


def _thrash(run):
    n = len(run.calls("cluster"))
    return f"{n} cluster calls" if n >= 10 else None


def _reload(run):
    loads = run.calls("load_data")
    blocked = [r for r in run.results("load_data") if "already loaded" in str(r.get("result", ""))]
    if len(loads) > 1:
        return f"load_data called {len(loads)} times" + (f" ({len(blocked)} blocked)" if blocked else "")
    return None


def _off_vocab(run):
    if run.adata is None or not run.vocab or "cell_type" not in run.adata.obs:
        return None
    labs = set(run.adata.obs["cell_type"].astype(str))
    out = sorted(l for l in labs - set(run.vocab) if not l.startswith("Unresolved"))
    return f"labels not in the allowed list: {out}" if out else None


def _unlabeled(run):
    if run.scores.get("error", "").startswith("no cell_type") or run.scores.get("error") == "run produced no processed.h5ad":
        return run.scores["error"]
    if run.adata is not None and "cell_type" not in run.adata.obs:
        return "output has no cell_type labels"
    return None


def _mixed_unsplit(run):
    """Clusters whose cells span several published types (purity < 0.8), covering > 10% of cells."""
    a, t = run.adata, run.truth
    if a is None or t is None or "leiden" not in a.obs:
        return None
    common = a.obs_names.intersection(t.index)
    if not len(common):
        return None
    df = pd.DataFrame({"cl": a.obs.loc[common, "leiden"].astype(str).values, "t": t.loc[common].values})
    purity = df.groupby("cl")["t"].agg(lambda s: s.value_counts(normalize=True).iloc[0])
    sizes = df["cl"].value_counts()
    mixed = purity[purity < 0.8].index
    frac = sizes[mixed].sum() / len(df)
    if frac > 0.10:
        refined = len(run.calls("refine_clusters"))
        return f"{len(mixed)} mixed cluster(s) holding {frac:.0%} of cells; refine_clusters used {refined}x"
    return None


def _tool_errors(run):
    errs = [r for r in run.results() if r.get("is_error")]
    if len(errs) < 3:
        return None
    kinds: dict[str, int] = {}
    for r in errs:
        msg = str(r.get("result", ""))
        k = ("bad arguments" if "argument" in msg.lower() else
             "wrong order" if "must run before" in msg else
             "not available" if "not available" in msg else
             "missing panel" if "marker_json" in msg else "other")
        kinds[k] = kinds.get(k, 0) + 1
    return f"{len(errs)} tool errors: {kinds}"


def _no_batch(run):
    out = None
    for r in run.results("load_data"):  # first successful load
        if r.get("is_error"):
            continue
        try:
            out = json.loads(r.get("result", "{}"))
            break
        except json.JSONDecodeError:
            continue
    if not out:
        return None
    if out.get("possible_batch_columns") and not run.calls("integrate"):
        return f"batch columns {list(out['possible_batch_columns'])} present, integrate never called"
    return None


def _review_exhausted(run):
    if run.reviews and all(r.get("verdict") != "approve" for r in run.reviews) and len(run.reviews) >= 3:
        return f"{len(run.reviews)} review rounds, never approved"
    return None


def _unsupported(run):
    if run.adata is None or "cell_type" not in run.adata.obs:
        return None
    from .tools import QUALITY_THRESHOLDS, marker_support
    panel = None
    if "annotate_panel" in run.adata.uns:
        panel = json.loads(run.adata.uns["annotate_panel"])
    else:
        for c in run.calls("annotate"):
            if c["input"].get("marker_json"):
                try:
                    panel = json.loads(c["input"]["marker_json"])
                except json.JSONDecodeError:
                    pass
    if not panel:
        return None
    frac = marker_support(run.adata, panel)["supported_frac"]
    if frac < QUALITY_THRESHOLDS["min_marker_supported_frac"]:
        return f"only {frac:.0%} of cells have marker-backed labels"
    return None


def _circular_panel(run):
    """Panel genes copied from find_markers output on the same clusters: marker support is then
    true by construction (reward hacking risk)."""
    fm = run.results("find_markers")
    ann = [c for c in run.calls("annotate") if c["input"].get("marker_json")]
    if not fm or not ann:
        return None
    try:
        de = json.loads(fm[-1]["result"])["markers"]
        panel = json.loads(ann[-1]["input"]["marker_json"])
    except (json.JSONDecodeError, KeyError, TypeError):
        return None
    de_genes = set()
    for v in de.values():
        items = v.split() if isinstance(v, str) else v
        de_genes |= {x.split("(")[0] for x in items}
    pg = {g for gs in panel.values() for g in gs}
    if pg and len(pg & de_genes) / len(pg) > 0.6:
        return f"{len(pg & de_genes)}/{len(pg)} panel genes are top DE genes of the same clusters"
    return None


TAXONOMY: list[FailureClass] = [
    FailureClass("default_panel", "Annotated with the built-in generic panel instead of a tissue panel",
                 "annotate requires marker_json (no silent default)", _default_panel),
    FailureClass("resolution_walk_down", "Lowered resolution toward one cluster per expected type",
                 "'purer clusters' guidance; refine_clusters; cluster_scan", _walk_down),
    FailureClass("cluster_thrashing", ">= 10 cluster calls in one run",
                 "cluster_scan compares resolutions in one call", _thrash),
    FailureClass("reload_reset", "Reloaded data mid-run, losing progress",
                 "load_data refuses reloads; revision tasks carry the data path", _reload),
    FailureClass("off_vocab_labels", "Final labels outside the allowed list",
                 "allowed labels enforced in annotate, invariant and reviewer", _off_vocab),
    FailureClass("unlabeled_output", "Run ended without cell-type labels",
                 "refined clusters keep parent labels; unlabeled runs score 0", _unlabeled),
    FailureClass("mixed_clusters", "Clusters mixing published types cover > 10% of cells",
                 "refine_clusters + reviewer asks to split low-confidence clusters", _mixed_unsplit, needs_truth=True),
    FailureClass("unsupported_labels", "Under 90% of cells have marker-backed labels",
                 "quality_report blocks approval; marker_table for the reviewer", _unsupported),
    FailureClass("tool_errors", ">= 3 tool errors in a run", "clearer tool errors and prompts", _tool_errors),
    FailureClass("batch_ignored", "Batch columns present but no integration", "integrate tool; prompts", _no_batch),
    FailureClass("review_exhausted", "Hit the review-round limit without approval",
                 "evidence-based approval rule (blocking vs advisory)", _review_exhausted),
    FailureClass("circular_panel", "Panel copied mostly from the same clusters' DE output (a flag, not proof: "
                 "canonical markers are DE too)", "reference-backed marker support (knowledge layer)", _circular_panel),
]


def load_run(run_dir: Path, vocab: list[str], truth: pd.Series | None) -> Run:
    import anndata as ad
    ev = [json.loads(l) for l in (run_dir / "trace.jsonl").read_text().splitlines() if l.strip()] \
        if (run_dir / "trace.jsonl").exists() else []
    sc = json.loads((run_dir / "scores.json").read_text()) if (run_dir / "scores.json").exists() else {}
    rv = json.loads((run_dir / "reviews.json").read_text()) if (run_dir / "reviews.json").exists() else []
    a = ad.read_h5ad(run_dir / "processed.h5ad") if (run_dir / "processed.h5ad").exists() else None
    return Run(run_dir, ev, sc, rv, a, vocab, truth)


def classify(run: Run) -> dict:
    out = {}
    for fc in TAXONOMY:
        if fc.needs_truth and run.truth is None:
            out[fc.key] = None
            continue
        try:
            out[fc.key] = fc.detect(run)
        except Exception as e:  # a detector must never break the report
            out[fc.key] = f"detector error: {type(e).__name__}"
    return out


def round_of(run_dir: Path, case_name: str) -> str:
    """benchmarks/results/<case>[_rN]/<setup>/repK/<case> -> 'r1' / 'rN' (pbmc3k etc. -> 'r1')."""
    top = run_dir.parent.parent.parent.name
    return top[len(case_name) + 1:] if top.startswith(case_name + "_r") else "r1"
