"""CLI.

    python -m scomicsagent run data.h5ad --goal "..." --model claude
    python -m scomicsagent run data.h5ad --model vllm:Qwen/Qwen3.8-27B --base-url http://gpu-node:8000/v1
    python -m scomicsagent run data.h5ad --model qwen --reviewer-model claude-opus
    python -m scomicsagent ping --model qwen        # check the endpoint can do tool calls
    python -m scomicsagent clean-doublets my_data.h5ad --batch-key sample   # no LLM needed
"""
import argparse
import json

from .llm import make_llm
from .orchestrator import Orchestrator


def _ping(llm):
    tools = [{"name": "add", "description": "Add two integers.",
              "input_schema": {"type": "object", "properties": {"a": {"type": "integer"},
                                                                 "b": {"type": "integer"}},
                               "required": ["a", "b"]}}]
    r = llm("Use the add tool to answer.", [{"role": "user", "content": "What is 2 + 3?"}], tools)
    if r.tool_calls:
        c = r.tool_calls[0]
        print(f"OK: model called {c.name}({json.dumps(c.input)}) | tokens in/out {r.input_tokens}/{r.output_tokens}")
    else:
        print(f"WARNING: no tool call returned. Text was: {r.text[:300]!r}\n"
              "For vLLM, serve with --enable-auto-tool-choice and the right --tool-call-parser.")


def clean_doublets(a):
    """Flag and remove doublets in a raw-count dataset; no LLM. Low-quality cells are excluded from
    detection (as DoubletFinder recommends) but kept in the outputs unless --drop-low-quality."""
    from pathlib import Path

    import anndata as ad
    import numpy as np

    from .tools import Workspace, registry
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.data).stem
    ws = Workspace(out_dir=out)
    registry.call("load_data", {"path": a.data}, ws)
    mito = "mt-" if any(str(g).startswith("mt-") for g in ws.adata.var_names) else "MT-"
    registry.call("qc_summary", {"mito_prefix": mito}, ws)
    if a.no_qc:
        registry.call("filter_cells", {"min_genes": 0, "max_genes": 10**9, "max_pct_mt": 100}, ws)
    else:
        registry.call("qc_filter_mad", {"batch_key": a.batch_key or ""}, ws)
    qc_pass = set(ws.adata.obs_names)
    d = registry.call("detect_doublets", {"batch_key": a.batch_key or "", "method": a.method,
                                          "doublet_rate": a.doublet_rate}, ws)
    calls = ws.adata.obs[[c for c in ("doublet_score", "doublet_score_scrublet", "doublet_pANN", "predicted_doublet")
                          if c in ws.adata.obs]].copy()
    full = ad.read_h5ad(a.data) if a.data.endswith(".h5ad") else ws.adata.copy()
    full.obs_names_make_unique()
    full.obs["qc_pass"] = full.obs_names.isin(list(qc_pass))
    for c in calls.columns:
        full.obs[c] = calls[c].reindex(full.obs_names).values
    full.obs["predicted_doublet"] = full.obs["predicted_doublet"].fillna(False).astype(bool)
    keep = ~full.obs["predicted_doublet"].values
    if a.drop_low_quality:
        keep &= full.obs["qc_pass"].values
    clean = full[keep].copy()
    full.write_h5ad(out / f"{stem}_doublets_flagged.h5ad")
    clean.write_h5ad(out / f"{stem}_doublets_removed.h5ad")
    plots = []
    if not a.no_plots:
        try:
            for n, k in [("normalize_hvg", {}), ("embed", {})]:
                registry.call(n, k, ws)
            for col in ("doublet_score", "predicted_doublet"):
                if col == "predicted_doublet":
                    ws.adata.obs[col] = ws.adata.obs[col].astype(str).astype("category")
                plots.append(registry.call("plot_umap", {"color": col}, ws).get("path"))
        except Exception as e:  # noqa: BLE001  plots are optional
            print(f"(skipped plots: {e})")
    per = d.get("per_sample") or {"all": {k: v for k, v in d.items() if k not in ("method", "n_doublets", "doublet_rate")}}
    rep = {"input": a.data, "method": d["method"], "cells_before": int(full.n_obs),
           "cells_failing_qc": int((~full.obs["qc_pass"]).sum()), "doublets_flagged": d["n_doublets"],
           "cells_after": int(clean.n_obs), "low_quality_removed": bool(a.drop_low_quality),
           "per_sample": per, "plots": [p for p in plots if p]}
    (out / "doublet_report.json").write_text(json.dumps(rep, indent=2, default=str))
    lines = [f"# Doublet report: {Path(a.data).name}", "",
             f"Method: {d['method']}. Flagged {d['n_doublets']:,} doublets among {len(qc_pass):,} QC-passing cells "
             f"({d['doublet_rate']:.1%}). Output keeps {clean.n_obs:,} of {full.n_obs:,} cells.", "",
             "| Sample | Cells | Expected rate | Called |", "|---|---|---|---|"]
    for s_, v in per.items():
        lines.append(f"| {s_} | {v.get('n_cells', '–')} | {v.get('expected_rate', '–')} | {v.get('called', v.get('skipped', '–'))} |")
    (out / "doublet_report.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nWrote {out}/{stem}_doublets_removed.h5ad (raw counts, doublets removed), "
          f"{stem}_doublets_flagged.h5ad (all cells, with scores), doublet_report.md/.json")


def main():
    ap = argparse.ArgumentParser(prog="scomicsagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    cd = sub.add_parser("clean-doublets", help="flag and remove doublets in your own raw-count data (no LLM)")
    cd.add_argument("data", help=".h5ad, 10x .h5 or 10x mtx directory with raw counts")
    cd.add_argument("--batch-key", default=None, help="obs column with sample/capture; doublets are called per sample")
    cd.add_argument("--method", default="consensus", choices=["consensus", "doubletfinder", "scrublet"])
    cd.add_argument("--doublet-rate", type=float, default=0, help="expected doublet fraction; 0 = 10x rule")
    cd.add_argument("--out", default="doublet_clean")
    cd.add_argument("--no-qc", action="store_true", help="skip MAD QC (use if the data are already QC-filtered)")
    cd.add_argument("--drop-low-quality", action="store_true", help="also remove cells failing QC")
    cd.add_argument("--no-plots", action="store_true")
    for name in ("run", "ping"):
        p = sub.add_parser(name)
        p.add_argument("--model", default=None,
                       help="provider:model or preset (claude, claude-opus, qwen). Default: $SCOMICSAGENT_MODEL or claude")
        p.add_argument("--base-url", default=None, help="Endpoint for OpenAI-compatible providers")
        if name == "run":
            p.add_argument("data")
            p.add_argument("--goal", default="QC, cluster and annotate cell types in this dataset.")
            p.add_argument("--out", default="scomicsagent_out")
            p.add_argument("--reviewer-model", default=None, help="Optional different model for the reviewer")
            p.add_argument("--reviewer-base-url", default=None)
            p.add_argument("--max-rounds", type=int, default=3)
            p.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    if a.cmd == "clean-doublets":
        clean_doublets(a)
        return

    llm = make_llm(a.model, base_url=a.base_url)
    if a.cmd == "ping":
        _ping(llm)
        return
    rev = make_llm(a.reviewer_model, base_url=a.reviewer_base_url) if a.reviewer_model else None
    res = Orchestrator(llm, a.out, a.max_rounds, verbose=not a.quiet, reviewer_llm=rev).run(a.data, a.goal)
    print(f"\nApproved: {res.approved} after {len(res.reviews)} review round(s)")
    print(f"Tokens: {res.tokens}")
    print(f"Outputs in {res.out_dir}/ : report.md, plan.json, reviews.json, trace.jsonl, {len(res.artifacts)} artifacts")


if __name__ == "__main__":
    main()
