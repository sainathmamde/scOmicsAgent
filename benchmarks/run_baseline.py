"""No-LLM baseline for any case: fixed pipeline + a marker panel, scanned over resolutions.

Usage:
  python benchmarks/run_baseline.py --case data/liver2026_case.json --panel benchmarks/panels/liver2026.json
  python benchmarks/run_baseline.py --case data/liver2026_case.json --panel ... --resolutions 0.5,1,1.5,2
QC uses fixed, permissive thresholds (min 200 genes, max 25% mito); everything else is default.
Reports every resolution and the best by macro-F1, and writes baseline_scores.json.
"""
import argparse
import json
from pathlib import Path

from scomicsagent import EvalCase, Workspace, registry, score
from scomicsagent.evaluate import load_truth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", required=True)
    ap.add_argument("--panel", required=True)
    ap.add_argument("--resolutions", default="0.3,0.6,1.0,1.5,2.0")
    ap.add_argument("--max-genes", type=int, default=8000)
    ap.add_argument("--max-pct-mt", type=float, default=25.0)
    ap.add_argument("--out", default=None)
    ap.add_argument("--batch", default=None, help="obs column to integrate on before clustering")
    ap.add_argument("--method", default="harmony", help="harmony, mnn, combat, scanorama or bbknn")
    a = ap.parse_args()

    case = EvalCase.from_json(a.case)
    panel = json.loads(Path(a.panel).read_text())
    out = Path(a.out or f"benchmarks/results/{case.name}/baseline{'_' + a.method if a.batch else ''}")
    mito = "mt-" if "'mt-'" in case.goal else "MT-"

    ws = Workspace(out_dir=out)
    registry.call("load_data", {"path": case.data_path}, ws)
    registry.call("qc_summary", {"mito_prefix": mito}, ws)
    f = registry.call("filter_cells", {"min_genes": 200, "max_genes": a.max_genes, "max_pct_mt": a.max_pct_mt}, ws)
    print(f"QC kept {f['cells_after']:,}/{f['cells_before']:,} cells")
    registry.call("normalize_hvg", {}, ws)
    registry.call("embed", {}, ws)
    if a.batch:
        h = registry.call("integrate", {"batch_key": a.batch, "method": a.method}, ws)
        print(f"{a.method} on {a.batch}: {h['n_batches']} batches, mixing {h['mixing_before']} -> "
              f"{h['mixing_after']} {h.get('invariant_violations', '')} {h.get('fallback', '')}")
    missing = {ct: [g for g in gs if g not in ws.adata.var_names] for ct, gs in panel.items()}
    missing = {k: v for k, v in missing.items() if v}
    if missing:
        print("Panel genes not in data:", missing)

    truth = load_truth(case, ws.adata.obs_names)
    rows = []
    for res in [float(x) for x in a.resolutions.split(",")]:
        c = registry.call("cluster", {"resolution": res}, ws)
        registry.call("annotate", {"marker_json": json.dumps(panel)}, ws)
        s = score(ws.adata, truth, label_map=case.label_map, n_published=len(truth))
        rows.append({"resolution": res, "n_clusters": c["n_clusters"], **s})
        print(f"res={res:<4} {c['n_clusters']:3d} clusters  ARI={s['ari']:.3f}  NMI={s['nmi']:.3f}  "
              f"acc={s['label_accuracy']:.3f}  macroF1={s['macro_f1']:.3f}")
    best = max(rows, key=lambda r: r["macro_f1"])
    print(f"\nBest: res={best['resolution']} acc={best['label_accuracy']:.3f} macroF1={best['macro_f1']:.3f} "
          f"ARI={best['ari']:.3f}")
    print("Per-class recall:", json.dumps(best["per_class_recall"], indent=1))
    out.mkdir(parents=True, exist_ok=True)
    (out / "baseline_scores.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
