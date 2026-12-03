"""Run the SenLearner agent on an annotated dataset, optionally scored against published calls.

Inputs:
  --data        .h5ad with RAW counts and obs columns for cell type, sample and (ideally) age
  --signature   senescence gene set: text file (one gene per line) or CSV (first column)
  --truth       optional CSV with columns barcode,senescent (published calls) for scoring

Compares the agents with a no-LLM baseline: SenLearner run directly with its defaults.

Usage:
  python benchmarks/run_senescence.py --data data/liver_counts.h5ad --signature data/senmayo_mouse.txt \\
      --cell-type-key cell_type --sample-key sample --age-key age --truth data/liver_sen_calls.csv \\
      --setups opus --n 3
  python benchmarks/run_senescence.py ... --baseline-only      # free: just SenLearner defaults + validation
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from senlearner import load_gene_set
from scomicsagent import Orchestrator, Workspace, make_llm, registry
from scomicsagent.evaluate import models_for_setup, trace_cost
from scomicsagent.senescence import score_senescence

SPEC = {"sonnet": "claude", "opus": "claude-opus", "haiku": "anthropic:claude-haiku-5-5", "qwen": "qwen"}


def baseline(a, sig, out: Path) -> dict:
    """SenLearner defaults (all features, as published), plus the same validation the agents get."""
    ws = Workspace(out_dir=out)
    for name, args in [("load_data", {"path": a.data}), ("qc_summary", {"mito_prefix": a.mito}),
                       ("normalize_hvg", {}),
                       ("sen_label", {"signature_genes": sig, "cell_type_key": a.cell_type_key, "sample_key": a.sample_key}),
                       ("sen_train", {"exclude_signature_from_features": False})]:
        registry.call(name, args, ws)
    val = registry.call("sen_validate", {"age_key": a.age_key or ""}, ws)
    row = {"setup": "senlearner_defaults", "rep": 1, "approved": val["recommended_verdict"] == "approve",
           "blocking": "; ".join(val["blocking"]), "usd": 0.0}
    if a.truth:
        row |= score_senescence(ws.adata, truth_series(a.truth))
    out.mkdir(parents=True, exist_ok=True)
    registry.call("save_data", {"filename": "processed.h5ad"}, ws)
    (out / "validation.json").write_text(json.dumps(val, indent=2, default=str))
    return row


def truth_series(path: str) -> pd.Series:
    df = pd.read_csv(path)
    return df.set_index(df.columns[0])[df.columns[1]].astype(bool)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--signature", required=True)
    ap.add_argument("--cell-type-key", default="cell_type")
    ap.add_argument("--sample-key", default="sample")
    ap.add_argument("--age-key", default="")
    ap.add_argument("--mito", default="mt-", help="mt- (mouse) or MT- (human)")
    ap.add_argument("--truth", default=None)
    ap.add_argument("--setups", default="opus")
    ap.add_argument("--n", type=int, default=1)
    ap.add_argument("--out", default="benchmarks/results/senescence")
    ap.add_argument("--baseline-only", action="store_true")
    a = ap.parse_args()

    sig = load_gene_set(a.signature)
    out = Path(a.out)
    rows = [baseline(a, sig, out / "baseline")]
    print("baseline:", rows[-1])
    if not a.baseline_only:
        goal = (f"Find senescent cells in each cell type with SenLearner and validate the calls. "
                f"Signature genes: {json.dumps(sig)}. Cell type column: '{a.cell_type_key}'. "
                f"Sample column: '{a.sample_key}'. Age column: '{a.age_key or 'none'}'. "
                f"Mitochondrial genes start with '{a.mito}'.")
        for rep in range(1, a.n + 1):
            for name in a.setups.split(","):
                main_m, _, rev = name.partition("+")
                d = out / name / f"rep{rep}"
                orch = Orchestrator(make_llm(SPEC[main_m]), d, mode="senescence",
                                    reviewer_llm=make_llm(SPEC[rev]) if rev else None)
                res = orch.run(a.data, goal)
                row = {"setup": name, "rep": rep, "approved": res.approved,
                       "usd": trace_cost(d / "trace.jsonl", models_for_setup(name))["usd"]}
                if a.truth and (d / "processed.h5ad").exists():
                    import anndata as ad
                    row |= score_senescence(ad.read_h5ad(d / "processed.h5ad"), truth_series(a.truth))
                rows.append(row)
                print(row)
    df = pd.DataFrame(rows)
    df.to_csv(out / "senescence_runs.csv", index=False)
    print("\n" + df.to_string(index=False))


if __name__ == "__main__":
    main()
