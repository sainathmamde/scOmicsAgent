"""Paper runner: runs a small matrix with a scripted model, resumes without re-running, builds the table."""
import sys
from pathlib import Path

from scomicsagent import EvalCase, Orchestrator, ScriptedLLM
from test_ablation import _policy

sys.path.insert(0, str(Path(__file__).parent.parent / "benchmarks"))
import paper_run  # noqa: E402


def test_matrix_resume_and_table(tmp_path, h5ad_path):
    import anndata as ad
    a = ad.read_h5ad(h5ad_path)
    a.obs[["truth"]].rename(columns={"truth": "cell_type"}).to_csv(tmp_path / "labels.csv")
    case = EvalCase("synth", h5ad_path, "annotate", labels_csv=str(tmp_path / "labels.csv"))
    calls = []

    def make(mode):
        return lambda d: Orchestrator(ScriptedLLM(_policy(h5ad_path, calls)), d, verbose=False, reviewer_mode=mode)
    setups = {"evidence": (make("evidence_llm"), {"default": "claude-sonnet-5-5"}),
              "scorecard": (make("scorecard"), {"default": "claude-sonnet-5-5"})}
    out = tmp_path / "paper"
    runs = paper_run.run_matrix([case], setups, 2, out)
    assert len(runs) == 4 and set(runs.status) == {"ran"}
    assert runs.label_accuracy.min() > 0.5
    n_review_calls = len(calls)
    again = paper_run.run_matrix([case], setups, 2, out)
    assert set(again.status) == {"cached"} and len(calls) == n_review_calls     # nothing re-run
    assert again.approved.notna().all()
    t = paper_run.table(again, [], out)
    assert set(t.setup) == {"evidence", "scorecard"} and (t.n == 2).all()
    assert "| evidence | 2 |" in (out / "table.md").read_text()


def test_cost_estimate_scales():
    assert paper_run.per_run_usd("opus@best3", None) == 3 * paper_run.per_run_usd("opus", None)
    assert paper_run.per_run_usd("opus~none", None) < paper_run.per_run_usd("opus", None)
    assert paper_run.per_run_usd("sonnet+opus", None) > paper_run.per_run_usd("sonnet", None)
