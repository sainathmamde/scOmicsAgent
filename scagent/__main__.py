"""CLI: python -m scagent run data.h5ad --goal "..." """
import argparse

from .llm import AnthropicLLM
from .orchestrator import Orchestrator


def main():
    ap = argparse.ArgumentParser(prog="scagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="Run the multi-agent analysis")
    r.add_argument("data")
    r.add_argument("--goal", default="QC, cluster and annotate cell types in this dataset.")
    r.add_argument("--out", default="scagent_out")
    r.add_argument("--model", default=None)
    r.add_argument("--reviewer-model", default=None, help="Optional different model for the reviewer")
    r.add_argument("--max-rounds", type=int, default=3)
    r.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    llm = AnthropicLLM(model=a.model)
    rev = AnthropicLLM(model=a.reviewer_model) if a.reviewer_model else None
    res = Orchestrator(llm, a.out, a.max_rounds, verbose=not a.quiet, reviewer_llm=rev).run(a.data, a.goal)
    print(f"\nApproved: {res.approved} after {len(res.reviews)} review round(s)")
    print(f"Tokens: {res.tokens}")
    print(f"Outputs in {res.out_dir}/ : report.md, plan.json, reviews.json, trace.jsonl, {len(res.artifacts)} artifacts")


if __name__ == "__main__":
    main()
