"""Capability regression suite: does the system still work, not just does the code run?

Three levels, cheapest first:
  offline   Deterministic, free. Re-runs the no-LLM pipeline on each case at a fixed setting and
            fails if accuracy / macro-F1 / ARI moved more than --tol from the recorded values.
            Catches tool changes that silently shift results (like the scaled-data marker bug).
  agent     Paid. Runs the agents (default: Sonnet, n=1 on PBMC 3k, about $0.50) and fails if mean
            accuracy falls more than --margin below the recorded floor.
  failures  Free. Re-checks the failure taxonomy on the newest runs and fails if a failure class
            that was fixed (expected count 0) reappears.

Recorded expectations live in benchmarks/regression_expected.json. After an intentional change
that moves results, re-record with --update (and say why in the commit message).

Usage:
  python benchmarks/regression.py offline
  python benchmarks/regression.py agent --setup sonnet --n 1
  python benchmarks/regression.py failures --results benchmarks/results/pbmc3k_regression
  python benchmarks/regression.py offline --update
Exit code 0 = pass, 1 = regression.
"""
import argparse
import json
import sys
from pathlib import Path

EXPECTED = Path(__file__).with_name("regression_expected.json")

PBMC_PANEL = {
    "CD4 T cells": ["IL7R", "CCR7", "CD3D", "LDHB"], "CD8 T cells": ["CD8A", "CD8B", "CD3D"],
    "NK cells": ["GNLY", "NKG7", "GZMB", "PRF1"], "B cells": ["MS4A1", "CD79A", "CD79B"],
    "CD14+ Monocytes": ["CD14", "LYZ", "S100A8", "S100A9"], "FCGR3A+ Monocytes": ["FCGR3A", "MS4A7", "LST1"],
    "Dendritic cells": ["FCER1A", "CST3", "CLEC10A"], "Megakaryocytes": ["PPBP", "PF4"],
}
OFFLINE_CASES = {
    "pbmc3k": {"data": "data/pbmc3k_counts.h5ad", "labels": "data/pbmc3k_labels.csv", "mito": "MT-",
               "panel": PBMC_PANEL, "resolution": 0.6},
    "liver2026": {"data": "data/liver2026_counts.h5ad", "labels": "data/liver2026_labels.csv", "mito": "MT-",
                  "panel": "benchmarks/panels/liver2026.json", "resolution": 1.0},
}
FIXED_FAILURES = ["default_panel", "reload_reset", "off_vocab_labels", "unlabeled_output", "cluster_thrashing"]


def offline_metrics(spec: dict) -> dict:
    from scomicsagent import EvalCase, Workspace, registry, score
    from scomicsagent.evaluate import load_truth
    import tempfile
    case = EvalCase("x", spec["data"], "", labels_csv=spec["labels"])
    ws = Workspace(out_dir=Path(tempfile.mkdtemp()))
    for name, a in [("load_data", {"path": spec["data"]}), ("qc_summary", {"mito_prefix": spec["mito"]}),
                    ("qc_filter_mad", {}), ("normalize_hvg", {}), ("embed", {}),
                    ("cluster", {"resolution": spec["resolution"]}),
                    ("annotate", {"marker_json": json.dumps(spec["panel"]) if isinstance(spec["panel"], dict)
                                  else Path(spec["panel"]).read_text()})]:
        registry.call(name, a, ws)
    truth = load_truth(case, ws.adata.obs_names)
    s = score(ws.adata, truth, n_published=len(truth))
    return {k: s[k] for k in ("label_accuracy", "macro_f1", "ari", "retention")}


def load_expected() -> dict:
    return json.loads(EXPECTED.read_text()) if EXPECTED.exists() else {}


def save_expected(d: dict):
    EXPECTED.write_text(json.dumps(d, indent=2) + "\n")


def cmd_offline(a) -> int:
    exp = load_expected()
    off = exp.setdefault("offline", {})
    failed, changed = False, False
    for name, spec in OFFLINE_CASES.items():
        if not Path(spec["data"]).exists():
            print(f"[skip] {name}: {spec['data']} missing (run its prepare script)")
            continue
        got = offline_metrics(spec)
        if a.update or name not in off:
            off[name] = got
            changed = True
            print(f"[recorded] {name}: {got}")
            continue
        for k, v in off[name].items():
            d = got[k] - v
            status = "ok" if abs(d) <= a.tol else "REGRESSION" if d < 0 else "CHANGED"
            failed |= status != "ok"
            print(f"[{status}] {name} {k}: expected {v:.3f}, got {got[k]:.3f} ({d:+.3f})")
    if changed:
        save_expected(exp)
    return 1 if failed else 0


def cmd_agent(a) -> int:
    sys.path.insert(0, str(Path(__file__).parent))
    from run_repeats import PBMC3K, setup
    from scomicsagent import run_repeats
    exp = load_expected()
    key = f"pbmc3k/{a.setup}"
    out = Path(a.results)
    runs, _ = run_repeats(PBMC3K, {a.setup: setup(a.setup)}, a.n, out, budget_usd=a.budget)
    acc = float(runs["label_accuracy"].fillna(0).mean())
    floor = exp.get("agent", {}).get(key)
    if a.update or floor is None:
        exp.setdefault("agent", {})[key] = round(acc, 3)
        save_expected(exp)
        print(f"[recorded] {key}: accuracy floor {acc:.3f}")
        return 0
    ok = acc >= floor - a.margin
    print(f"[{'ok' if ok else 'REGRESSION'}] {key}: mean accuracy {acc:.3f} vs floor {floor:.3f} (margin {a.margin})")
    return 0 if ok else 1


def cmd_failures(a) -> int:
    import glob
    from scomicsagent.failures import classify, load_run
    dirs = sorted(glob.glob(f"{a.results}/*/rep*/*"))
    dirs = [Path(d) for d in dirs if Path(d, "trace.jsonl").exists()]
    if not dirs:
        print(f"No runs under {a.results}")
        return 1
    bad = 0
    for d in dirs:
        found = classify(load_run(d, [], None))
        hits = {k: found[k] for k in FIXED_FAILURES if found.get(k)}
        bad += bool(hits)
        print(f"[{'REGRESSION' if hits else 'ok'}] {d}: {hits or 'no fixed failure classes reappeared'}")
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("offline"); o.add_argument("--tol", type=float, default=0.01); o.add_argument("--update", action="store_true")
    g = sub.add_parser("agent"); g.add_argument("--setup", default="sonnet"); g.add_argument("--n", type=int, default=1)
    g.add_argument("--margin", type=float, default=0.02); g.add_argument("--budget", type=float, default=3.0)
    g.add_argument("--results", default="benchmarks/results/pbmc3k_regression"); g.add_argument("--update", action="store_true")
    f = sub.add_parser("failures"); f.add_argument("--results", default="benchmarks/results/pbmc3k_regression")
    a = ap.parse_args()
    sys.exit({"offline": cmd_offline, "agent": cmd_agent, "failures": cmd_failures}[a.cmd](a))


if __name__ == "__main__":
    main()
