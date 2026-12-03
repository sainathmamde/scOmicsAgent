"""Tests for make_case, find_cellxgene, run_repeats and trace_cost (no network)."""
import io
import json
import subprocess
import sys
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import scipy.sparse as sp

from conftest import make_pbmc_like
from scomicsagent import EvalCase, Orchestrator, ScriptedLLM, run_repeats, trace_cost

ROOT = Path(__file__).resolve().parents[1]
ONTO = {"T cell": "CD4-positive, alpha-beta T cell", "B cell": "B cell", "Monocyte": "classical monocyte",
        "NK cell": "natural killer cell", "junk": "junk"}


def cellxgene_like(path):
    """Mimic CELLxGENE: Ensembl var_names + feature_name, normalized X, counts in .raw, ontology labels."""
    a = make_pbmc_like()
    a = a[a.obs.truth != "junk"].copy()
    counts = a.X.copy()
    ens = [f"ENSG{i:011d}" for i in range(a.n_vars)]
    var = pd.DataFrame({"feature_name": list(a.var_names)}, index=ens)
    norm = counts.multiply(1e4 / counts.sum(1)).tocsr()
    norm.data = np.log1p(norm.data)
    b = ad.AnnData(norm.astype(np.float32), obs=pd.DataFrame(
        {"cell_type": a.obs.truth.map(ONTO).values, "tissue": "blood", "organism": "Homo sapiens",
         "is_primary_data": True}, index=a.obs_names), var=var)
    b.raw = ad.AnnData(counts, obs=b.obs[[]], var=var)
    b.write_h5ad(path)


def test_make_case_handles_cellxgene_format(tmp_path):
    src = tmp_path / "cxg.h5ad"
    cellxgene_like(src)
    r = subprocess.run([sys.executable, str(ROOT / "benchmarks/make_case.py"), "--h5ad", str(src),
                        "--name", "cxg", "--out", str(tmp_path), "--max-cells", "600"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    c = ad.read_h5ad(tmp_path / "cxg_counts.h5ad")
    assert "CD3D" in c.var_names and not c.var_names[0].startswith("ENSG")
    v = c.X.data
    assert np.allclose(v, np.round(v)) and v.max() > 5  # raw counts, not log values
    lab = pd.read_csv(tmp_path / "cxg_labels.csv")
    assert set(lab.label) == {"CD4-positive, alpha-beta T cell", "B cell", "classical monocyte", "natural killer cell"}
    assert 550 <= c.n_obs <= 650  # stratified subsample
    case = EvalCase.from_json(tmp_path / "cxg_case.json")
    assert "human blood" in case.goal and "MT-" in case.goal
    assert "classical monocyte" in case.full_goal()


def test_ontology_labels_match_agent_names():
    from scomicsagent.evaluate import map_labels
    truth = {"CD4-positive, alpha-beta T cell", "classical monocyte", "natural killer cell", "B cell"}
    got = list(map_labels(pd.Series(["CD4 T cell", "Classical monocyte", "NK cell", "B cell"]), truth, {}))
    assert got == ["CD4-positive, alpha-beta T cell", "classical monocyte", "natural killer cell", "B cell"]


def test_finder_filters(tmp_path, monkeypatch):
    sys.path.insert(0, str(ROOT / "benchmarks"))
    import find_cellxgene as f
    def ds(pub, n, dis="normal", assay="10x 3' v3", types=8, org="Homo sapiens"):
        return {"published_at": pub, "cell_count": n, "organism": [{"label": org}],
                "disease": [{"label": dis}], "assay": [{"label": assay}], "tissue": [{"label": "lung"}],
                "cell_type": [{"label": f"t{i}"} for i in range(types)], "title": f"{pub}-{n}",
                "assets": [{"filetype": "H5AD", "url": f"https://x/{pub}-{n}.h5ad", "filesize": 1e8}]}
    data = [ds("2026-09-01", 12000), ds("2025-01-01", 12000), ds("2026-09-01", 900000),
            ds("2026-10-01", 9000, dis="COVID-19"), ds("2026-10-01", 9000, assay="Smart-seq2"),
            ds("2026-11-01", 20000)]
    monkeypatch.setattr(f.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(json.dumps(data).encode()))
    monkeypatch.setattr(sys, "argv", ["x"])
    monkeypatch.chdir(tmp_path)
    f.main()
    rows = json.loads((tmp_path / "cellxgene_candidates.json").read_text())
    assert sorted(r["title"] for r in rows) == ["2026-09-01-12000", "2026-11-01-20000"]


def test_run_repeats_and_cost(tmp_path, h5ad_path):
    from test_core import simulated_team
    case = EvalCase("syn", h5ad_path, "g", truth_key="truth", ignore_labels=["junk"])

    def make(d):
        policy, _ = simulated_team(h5ad_path)
        llm = ScriptedLLM(policy)
        orig = llm.__call__
        def with_usage(system, messages, tools=None):
            r = orig(system, messages, tools)
            r.input_tokens, r.output_tokens = 1000, 100
            return r
        llm.__call__ = with_usage
        return Orchestrator(lambda s, m, t=None: with_usage(s, m, t), d, verbose=False)
    setups = {"a": (make, {"default": "claude-sonnet-5-5"}),
              "b": (make, {"default": "claude-sonnet-5-5", "reviewer": "claude-opus-5-5"})}
    runs, summ = run_repeats(case, setups, 2, tmp_path / "rep")
    assert len(runs) == 4 and set(runs.setup) == {"a", "b"}
    assert (runs.label_accuracy > 0.95).all()
    a_cost, b_cost = runs.groupby("setup").usd.mean()
    assert a_cost > 0 and b_cost > a_cost  # opus reviewer priced higher
    md = (tmp_path / "rep" / "summary.md").read_text()
    assert "| a | 2 | 100% |" in md
    t = trace_cost(tmp_path / "rep" / "a" / "rep1" / "syn" / "trace.jsonl", {"default": "claude-sonnet-5-5"})
    assert t["usd"] == a_cost and "executor" in t["by_agent"]


def test_rescore_repeats_rebuilds_summary(tmp_path, h5ad_path):
    from scomicsagent import rescore_repeats
    from test_core import simulated_team
    case = EvalCase("syn", h5ad_path, "g", truth_key="truth", ignore_labels=["junk"])
    def make(d):
        policy, _ = simulated_team(h5ad_path)
        return Orchestrator(ScriptedLLM(policy), d, verbose=False)
    run_repeats(case, {"a": (make, {"default": "claude-sonnet-5-5"})}, 2, tmp_path / "r")
    runs, summ = rescore_repeats(tmp_path / "r", case)
    assert len(runs) == 2 and (runs.label_accuracy > 0.95).all()
    assert (tmp_path / "r" / "summary.md").read_text().count("| a |") == 1


def test_trace_cost_prices_cache(tmp_path):
    t = tmp_path / "trace.jsonl"
    t.write_text("\n".join(json.dumps(e) for e in [
        {"agent": "executor", "kind": "usage", "input_tokens": 1_000_000, "output_tokens": 0,
         "cache_read_tokens": 10_000_000, "cache_write_tokens": 1_000_000},
        {"agent": "reviewer", "kind": "usage", "input_tokens": 1_000_000, "output_tokens": 1_000_000}]))
    c = trace_cost(t, {"default": "claude-sonnet-5-5", "reviewer": "claude-opus-5-5"})
    assert abs(c["usd"] - (2.0 + 1.0 + 2.5 + 4.0 + 20.0)) < 1e-6


def test_rescore_repeats_without_runs_csv(tmp_path, h5ad_path):
    """Interrupted job: no runs.csv. Rescore must still work and price runs from traces."""
    from scomicsagent import rescore_repeats
    from test_core import simulated_team
    case = EvalCase("syn", h5ad_path, "g", truth_key="truth", ignore_labels=["junk"])
    def make(d):
        policy, _ = simulated_team(h5ad_path)
        return Orchestrator(ScriptedLLM(policy), d, verbose=False)
    run_repeats(case, {"sonnet+opus": (make, {"default": "claude-sonnet-5-5"})}, 1, tmp_path / "r")
    (tmp_path / "r" / "runs.csv").unlink()
    runs, _ = rescore_repeats(tmp_path / "r", case)
    assert len(runs) == 1 and "usd" in runs and "| sonnet+opus | 1 |" in (tmp_path / "r" / "summary.md").read_text()
