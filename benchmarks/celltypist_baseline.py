"""External baseline: CellTypist on the same fixed pipeline, scored against published labels.

Usage:
  python benchmarks/celltypist_baseline.py --case pbmc3k --model Immune_All_Low.pkl
  python benchmarks/celltypist_baseline.py --case data/liver2026_case.json --model Healthy_Human_Liver.pkl \
      --label-map benchmarks/panels/celltypist_liver_map.json
CellTypist names often differ from the published ones ('Classical monocytes' vs 'CD14+ Monocytes').
Labels are matched with the same rules as the agent (normalization, synonyms, token containment);
anything still unmatched is listed so you can add it to a --label-map JSON {celltypist: published}.
Writes benchmarks/results/<case>/celltypist_<model>/scores.json, which paper_run.py picks up.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from run_repeats import PBMC3K  # noqa: E402

from scomicsagent import EvalCase, Workspace, registry, score  # noqa: E402
from scomicsagent.evaluate import load_truth  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="pbmc3k")
    ap.add_argument("--model", default="Immune_All_Low.pkl")
    ap.add_argument("--resolution", type=float, default=1.0, help="Leiden resolution for majority voting")
    ap.add_argument("--no-majority-voting", action="store_true")
    ap.add_argument("--label-map", default=None, help="JSON {celltypist label: published label}")
    a = ap.parse_args()

    case = PBMC3K if a.case == "pbmc3k" else EvalCase.from_json(a.case)
    mito = "mt-" if "'mt-'" in case.goal else "MT-"
    out = Path(f"benchmarks/results/{case.name}/celltypist_{Path(a.model).stem}")
    ws = Workspace(out_dir=out)
    for name, k in [("load_data", {"path": case.data_path}), ("qc_summary", {"mito_prefix": mito}),
                    ("qc_filter_mad", {}), ("normalize_hvg", {}), ("embed", {}),
                    ("cluster", {"resolution": a.resolution})]:
        registry.call(name, k, ws)
    r = registry.call("celltypist_annotate", {"model": a.model, "majority_voting": not a.no_majority_voting}, ws)
    ws.adata.obs["cell_type"] = ws.adata.obs["celltypist_label"]
    label_map = dict(case.label_map or {})
    if a.label_map:
        label_map |= json.loads(Path(a.label_map).read_text())
    truth = load_truth(case, ws.adata.obs_names)
    s = score(ws.adata, truth, label_map=label_map, n_published=len(truth))
    s = {k: v for k, v in s.items() if k != "per_class_recall"} | {
        "model": a.model, "resolution": a.resolution, "majority_voting": not a.no_majority_voting,
        "n_model_types": r["n_model_types"], "per_class_recall": s.get("per_class_recall")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "scores.json").write_text(json.dumps(s, indent=2, default=str))
    print(f"CellTypist {a.model} on {case.name}: acc={s['label_accuracy']:.3f} macroF1={s['macro_f1']:.3f} "
          f"ARI={s['ari']:.3f}")
    if s.get("unmapped_pred_labels"):
        print("Unmatched CellTypist labels (scored wrong; add to --label-map if they correspond to a "
              "published type):", s["unmapped_pred_labels"])


if __name__ == "__main__":
    main()
