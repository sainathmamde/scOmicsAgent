"""Run the whole Planner -> Executor <-> Reviewer -> Writer workflow offline.

A rule-based policy stands in for the LLM (no API key needed). The executor
over-clusters on purpose, the reviewer rejects it, and the executor fixes it.
Usage: python examples/demo_offline.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))

from conftest import make_pbmc_like  # noqa: E402
from test_core import simulated_team  # noqa: E402

from scomicsagent import Orchestrator, ScriptedLLM  # noqa: E402

out = Path("demo_out")
out.mkdir(exist_ok=True)
data = out / "pbmc_like.h5ad"
make_pbmc_like().write_h5ad(data)

policy, _ = simulated_team(str(data))
res = Orchestrator(ScriptedLLM(policy), out / "run", max_rounds=3).run(str(data), "QC, cluster, annotate")
print("\nReview verdicts:", [r["verdict"] for r in res.reviews])
print("Artifacts:", res.artifacts)
