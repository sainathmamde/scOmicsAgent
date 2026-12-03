"""CLI.

    python -m scomicsagent run data.h5ad --goal "..." --model claude
    python -m scomicsagent run data.h5ad --model vllm:Qwen/Qwen3.8-27B --base-url http://gpu-node:8000/v1
    python -m scomicsagent run data.h5ad --model qwen --reviewer-model claude-opus
    python -m scomicsagent ping --model qwen        # check the endpoint can do tool calls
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


def main():
    ap = argparse.ArgumentParser(prog="scomicsagent")
    sub = ap.add_subparsers(dest="cmd", required=True)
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
