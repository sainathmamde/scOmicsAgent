"""One command for the paper's main table: cases x setups x repeats, with a cost estimate first.

Default matrix (7 setups):
  sonnet, opus, sonnet+opus          model choice
  opus~judgment, opus~scorecard,     reviewer ablation (LLM judgment only / scorecard without LLM /
  opus~none                          no review); plain 'opus' is the evidence-based LLM reviewer
  opus@best3                         best of 3 runs picked by the label-free reward

Usage:
  python benchmarks/paper_run.py --dry-run                          # plan + cost estimate, no API calls
  python benchmarks/paper_run.py --n 3 --budget 80
  python benchmarks/paper_run.py --cases pbmc3k --setups opus,opus~scorecard --n 5
Resumable: finished runs (processed.h5ad present) are re-scored, not re-run, so a stopped run
can be restarted with the same command. Free baselines found under benchmarks/results/<case>/
(fixed pipeline, CellTypist) are added to the table.

Outputs in benchmarks/results/paper/: runs.csv (one row per run), table.md, table.csv.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from run_repeats import PBMC3K, setup  # noqa: E402

from scomicsagent import EvalCase, rescore, run_benchmark  # noqa: E402
from scomicsagent.evaluate import trace_cost  # noqa: E402

DEFAULT_CASES = "pbmc3k,data/liver2026_case.json"
DEFAULT_SETUPS = "sonnet,opus,sonnet+opus,opus~judgment,opus~scorecard,opus~none,opus@best3"
# Rough USD per single analysis, used only when no earlier runs exist to estimate from.
FALLBACK_USD = {"sonnet": 0.6, "opus": 3.0, "haiku": 0.2, "qwen": 0.0}
METRICS = ["label_accuracy", "macro_f1", "ari", "nmi", "retention", "review_rounds"]


def load_case(spec: str) -> EvalCase:
    if spec == "pbmc3k":
        return PBMC3K
    if not Path(spec).exists():
        raise SystemExit(f"Case file {spec} not found. Build it with benchmarks/make_case.py, or drop it "
                         "from --cases (e.g. --cases pbmc3k).")
    return EvalCase.from_json(spec)


def per_run_usd(name: str, history: pd.DataFrame | None) -> float:
    """Expected cost of one analysis for a setup, from earlier runs if possible."""
    if history is not None and len(history) and name in set(history.setup):
        v = history.loc[history.setup == name, "usd"].dropna()
        if len(v):
            return float(v.mean())
    base, _, sel = name.partition("@")
    base, _, mode = base.partition("~")
    main, _, rev = base.partition("+")
    if history is not None and len(history) and main in set(history.setup):
        usd = float(history.loc[history.setup == main, "usd"].mean())
    else:
        usd = FALLBACK_USD.get(main, 1.0)
        if rev:  # reviewer is roughly a sixth of the tokens
            usd = usd * 5 / 6 + FALLBACK_USD.get(rev, 1.0) / 6
    if mode in ("scorecard", "none"):
        usd *= 0.85
    if sel.startswith("best"):
        usd *= int(sel[4:])
    return usd


def history_for(case: EvalCase, out: Path) -> pd.DataFrame | None:
    frames = [pd.read_csv(p) for p in [out / case.name / "runs.csv", Path(f"benchmarks/results/{case.name}/runs.csv")]
              if p.exists()]
    frames = [f for f in frames if {"setup", "usd"} <= set(f.columns)]
    return pd.concat(frames, ignore_index=True) if frames else None


def run_matrix(cases: list[EvalCase], setups: dict, n: int, out: Path, budget: float | None = None,
               models_for: dict | None = None) -> pd.DataFrame:
    """setups: {name: (make_orchestrator, models)}. Skips runs already on disk (re-scores them)."""
    rows, spent = [], 0.0
    for case in cases:
        for rep in range(1, n + 1):
            for name, (make, models) in setups.items():
                d = out / case.name / name / f"rep{rep}"
                run_dir = d / case.name
                done = (run_dir / "processed.h5ad").exists()
                if not done and budget is not None and spent >= budget:
                    print(f"Budget ${budget} reached (${spent:.2f}); skipping {case.name} {name} rep{rep}.")
                    continue
                if done:
                    row = {"approved": None} | rescore(run_dir, case)
                    status = "cached"
                else:
                    row = run_benchmark([case], make, d).iloc[0].to_dict()
                    status = "ran"
                trace = run_dir / "trace.jsonl"
                usd = trace_cost(trace, models)["usd"] if trace.exists() else 0.0
                if status == "ran":
                    spent += usd
                row |= {"case": case.name, "setup": name, "rep": rep, "usd": usd, "status": status}
                rows.append(row)
                print(f"[{case.name} | {name} | rep{rep}] {status} acc={row.get('label_accuracy')} "
                      f"f1={row.get('macro_f1')} ${usd:.2f} (new spend ${spent:.2f})", flush=True)
    return pd.DataFrame(rows)


def baselines(case: EvalCase) -> list[dict]:
    """Free baselines already computed for this case. The fixed pipeline reports its best
    resolution chosen WITH the labels, so it is an oracle upper bound, not a fair competitor."""
    rows = []
    roots = [Path(f"benchmarks/results/{case.name}")] + ([Path("benchmarks/pbmc3k/results")] if case.name == "pbmc3k" else [])
    for root in roots:
        for p in sorted(root.glob("**/baseline_scores.json")):
            s = json.loads(p.read_text())
            best = max(s, key=lambda r: r.get("macro_f1", -1)) if isinstance(s, list) else s
            tag = p.parent.name if p.parent != root else "fixed pipeline"
            rows.append({"case": case.name, "setup": f"[baseline] {tag}, best resolution (oracle)",
                         **{m: best.get(m) for m in METRICS if m in best}, "usd": 0.0, "n": 1})
        for p in sorted(root.glob("celltypist_*/scores.json")):
            s = json.loads(p.read_text())
            rows.append({"case": case.name, "setup": f"[baseline] CellTypist {s.get('model', p.parent.name)}",
                         **{m: s.get(m) for m in METRICS if m in s}, "usd": 0.0, "n": 1})
    return rows


def table(runs: pd.DataFrame, extra: list[dict], out: Path) -> pd.DataFrame:
    agg = []
    for (case, name), g in runs.groupby(["case", "setup"], sort=False):
        r = {"case": case, "setup": name, "n": len(g), "usd": g.usd.mean()}
        for m in METRICS:
            if m in g:
                r[m] = g[m].mean()
                r[m + "_sd"] = g[m].std(ddof=1) if len(g) > 1 else 0.0
        if "approved" in g and g.approved.notna().any():
            r["approved_rate"] = g.approved.dropna().astype(float).mean()
        agg.append(r)
    t = pd.DataFrame(agg + extra)
    t.to_csv(out / "table.csv", index=False)
    f = lambda r, m: (f"{r[m]:.3f} ± {r.get(m + '_sd', 0) or 0:.3f}" if pd.notna(r.get(m)) else "–")
    lines = []
    for case, g in t.groupby("case", sort=False):
        lines += [f"### {case}", "", "| Setup | n | Accuracy | Macro-F1 | ARI | Approved | $/run |",
                  "|---|---|---|---|---|---|---|"]
        for _, r in g.iterrows():
            ap = f"{r['approved_rate']:.0%}" if pd.notna(r.get("approved_rate")) else "–"
            lines.append(f"| {r['setup']} | {int(r['n'])} | {f(r, 'label_accuracy')} | {f(r, 'macro_f1')} | "
                         f"{f(r, 'ari')} | {ap} | ${r['usd']:.2f} |")
        lines.append("")
    (out / "table.md").write_text("\n".join(lines))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", default=DEFAULT_CASES, help="comma list: 'pbmc3k' and/or *_case.json paths")
    ap.add_argument("--setups", default=DEFAULT_SETUPS)
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--budget", type=float, default=None, help="stop starting new runs past this new spend (USD)")
    ap.add_argument("--out", default="benchmarks/results/paper")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and cost estimate only")
    ap.add_argument("--yes", action="store_true", help="skip the confirmation prompt")
    a = ap.parse_args()

    out = Path(a.out)
    cases = [load_case(c) for c in a.cases.split(",")]
    for c in cases:
        if not Path(c.data_path).exists():
            raise SystemExit(f"{c.name}: {c.data_path} not found.")
    names = a.setups.split(",")
    setups = {s: setup(s) for s in names}

    total, plan = 0.0, []
    for c in cases:
        hist = history_for(c, out)
        for s in names:
            todo = sum(not (out / c.name / s / f"rep{r}" / c.name / "processed.h5ad").exists()
                       for r in range(1, a.n + 1))
            usd = per_run_usd(s, hist)
            total += todo * usd
            plan.append(f"  {c.name:<16} {s:<16} {todo}/{a.n} to run  ~${usd:.2f} each")
    print(f"Plan: {len(cases)} cases x {len(names)} setups x {a.n} repeats -> {out}")
    print("\n".join(plan))
    print(f"Estimated new spend: ~${total:.0f}" + (f" (budget cap ${a.budget:.0f})" if a.budget else ""))
    print("Estimates come from earlier runs where available, otherwise rough defaults; best-of-N counts N runs.")
    if a.dry_run:
        return
    if not a.yes and input("Start? [y/N] ").strip().lower() != "y":
        return
    out.mkdir(parents=True, exist_ok=True)
    runs = run_matrix(cases, setups, a.n, out, a.budget)
    flat = runs.drop(columns=[c for c in ["per_class_recall"] if c in runs])
    flat.to_csv(out / "runs.csv", index=False)
    for c in cases:
        if len(runs) and (runs.case == c.name).any():
            flat[flat.case == c.name].to_csv(out / c.name / "runs.csv", index=False)
    table(runs, [b for c in cases for b in baselines(c)], out)
    print("\n" + (out / "table.md").read_text())
    print(f"New spend ${runs.loc[runs.status == 'ran', 'usd'].sum():.2f}. Rows in {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
