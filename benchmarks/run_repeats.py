"""Run a benchmark case several times per setup and report mean ± SD with cost.

Usage:
  python benchmarks/run_repeats.py --case pbmc3k --n 5
  python benchmarks/run_repeats.py --case data/lung_2026_case.json --n 3 --budget 5
  python benchmarks/run_repeats.py --case pbmc3k --n 3 --setups sonnet,sonnet+opus,opus

Setups:
  sonnet        all agents on Claude Sonnet 5.5
  sonnet+opus   Sonnet agents, Opus 5.5 reviewer
  opus          all agents on Opus 5.5
  haiku         all agents on Claude Haiku 5.5
  qwen          all agents on Qwen3.8-27B via vLLM ($SCOMICSAGENT_BASE_URL); cost reported as $0
  qwen+opus     Qwen agents, Opus reviewer
  <setup>@best3 run 3 analyses, keep the one with the highest label-free reward (e.g. opus@best3)
  <setup>~judgment / ~scorecard / ~none   reviewer ablations (LLM judgment only / scorecard, no LLM / no review)
Outputs in benchmarks/results/<case>/: runs.csv, summary.csv, summary.md, one folder per run.
"""
import argparse
from pathlib import Path

from scomicsagent import EvalCase, Orchestrator, make_llm, run_repeats

PBMC3K = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad",
                  "QC, cluster and annotate the major PBMC cell types at the resolution of a standard PBMC atlas.",
                  labels_csv="data/pbmc3k_labels.csv")

M = {"sonnet": "claude-sonnet-5-5", "opus": "claude-opus-5-5", "haiku": "claude-haiku-5-5",
     "qwen": "Qwen/Qwen3.8-27B"}
SPEC = {"sonnet": "claude", "opus": "claude-opus", "haiku": "anthropic:claude-haiku-5-5", "qwen": "qwen"}


def setup(name: str):
    """'sonnet', 'sonnet+opus', 'opus@best3' (best of 3 by label-free reward), and reviewer
    ablations 'opus~judgment' (LLM judgment only), 'opus~scorecard' (no LLM reviewer),
    'opus~none' (no review)."""
    if "~" in name:
        base, _, mode = name.partition("~")
        modes = {"judgment": "judgment_llm", "scorecard": "scorecard", "none": "none", "evidence": "evidence_llm"}
        if mode not in modes:
            raise SystemExit(f"Unknown reviewer mode '{mode}'; use {list(modes)}")
        inner, models = setup(base)
        def make(d, inner=inner):
            o = inner(d)
            o.reviewer_mode = modes[mode]
            return o
        return make, models
    base, _, sel = name.partition("@")
    if sel:
        if not sel.startswith("best") or not sel[4:].isdigit():
            raise SystemExit(f"Unknown selection '{sel}'; use @best<N>, e.g. opus@best3")
        inner, models = setup(base)
        from scomicsagent.selection import BestOfN
        return (lambda d: BestOfN(inner, d, n=int(sel[4:]), batch_key="donor_id", reference="panglaodb")), models
    main, _, rev = name.partition("+")
    if main not in SPEC or (rev and rev not in SPEC):
        raise SystemExit(f"Unknown setup '{name}'. Use names like sonnet, opus, haiku, qwen, sonnet+opus.")

    def make(d):
        return Orchestrator(make_llm(SPEC[main]), d, verbose=False,
                            reviewer_llm=make_llm(SPEC[rev]) if rev else None)
    models = {"default": M[main]}
    if rev:
        models["reviewer"] = M[rev]
    return make, models


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--case", default="pbmc3k", help="'pbmc3k' or path to a *_case.json from make_case.py")
    ap.add_argument("--n", type=int, default=3)
    ap.add_argument("--setups", default="sonnet,sonnet+opus")
    ap.add_argument("--budget", type=float, default=None, help="Stop when estimated spend passes this (USD)")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    case = PBMC3K if a.case == "pbmc3k" else EvalCase.from_json(a.case)
    if not Path(case.data_path).exists():
        raise SystemExit(f"{case.data_path} not found. For pbmc3k run benchmarks/pbmc3k/prepare.py first.")
    setups = {s: setup(s) for s in a.setups.split(",")}
    out = Path(a.out or f"benchmarks/results/{case.name}")
    print(f"Case {case.name}: {a.n} repeats x {list(setups)} -> {out}")
    runs, summ = run_repeats(case, setups, a.n, out, budget_usd=a.budget)
    print("\n" + (out / "summary.md").read_text())
    print(f"Total spend ~${runs['usd'].sum():.2f}. Per-run rows in {out / 'runs.csv'}")


if __name__ == "__main__":
    main()
