"""Failure-taxonomy detectors on synthetic traces with known failures."""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from scomicsagent.failures import Run, classify

ROOT = Path(__file__).resolve().parents[1]


def ev_call(name, **inp):
    return {"kind": "tool_call", "name": name, "input": inp}


def ev_res(name, result, err=False):
    return {"kind": "tool_result", "name": name, "result": result if isinstance(result, str) else json.dumps(result),
            "is_error": err}


def make_run(events, scores=None, reviews=None, vocab=None):
    return Run(Path("."), events, scores or {}, reviews or [], None, vocab or [], None)


def test_detects_bad_run_patterns():
    events = [ev_call("load_data", path="x"), ev_res("load_data", {"possible_batch_columns": {"donor_id": 6}}),
              ev_call("load_data", path="out.h5ad"), ev_res("load_data", "ToolError: already loaded", True)]
    for r in [0.8, 0.4, 0.2, 0.1, 0.05, 0.1, 0.05, 0.04, 0.03, 0.02]:
        events += [ev_call("cluster", resolution=r)]
    events += [ev_call("annotate"), ev_res("annotate", "ToolError: Pass marker_json", True),
               ev_call("plot_umap", color="x"), ev_res("plot_umap", "ToolError: 'embed' must run before", True),
               ev_call("plot_umap", color="y"), ev_res("plot_umap", "ToolError: 'embed' must run before", True)]
    found = classify(make_run(events, reviews=[{"verdict": "revise"}] * 3))
    for k in ["default_panel", "resolution_walk_down", "cluster_thrashing", "reload_reset", "tool_errors",
              "batch_ignored", "review_exhausted"]:
        assert found[k], k
    assert found["mixed_clusters"] is None  # needs truth


def test_clean_run_has_no_failures():
    events = [ev_call("load_data", path="x"), ev_res("load_data", {"possible_batch_columns": {"donor_id": 2}}),
              ev_call("integrate", batch_key="donor_id"), ev_call("cluster_scan", resolutions=["0.5", "1"]),
              ev_call("cluster", resolution=1.0), ev_call("annotate", marker_json='{"T cell": ["CD3D"]}')]
    found = classify(make_run(events, reviews=[{"verdict": "approve"}]))
    assert not any(v for k, v in found.items() if k != "mixed_clusters")


def test_circular_panel_detected():
    de = {"markers": {"0": "CD3D(3.1) CD3E(2.9) IL7R(2.0)", "1": "MS4A1(4.0) CD79A(3.5) CD79B(3.0)"}}
    panel = json.dumps({"T cell": ["CD3D", "CD3E", "IL7R"], "B cell": ["MS4A1", "CD79A"]})
    found = classify(make_run([ev_call("find_markers"), ev_res("find_markers", de),
                               ev_call("annotate", marker_json=panel)]))
    assert "5/5" in found["circular_panel"]
    indep = json.dumps({"T cell": ["TRAC", "CD2"], "B cell": ["CD19", "PAX5"]})
    found = classify(make_run([ev_call("find_markers"), ev_res("find_markers", de),
                               ev_call("annotate", marker_json=indep)]))
    assert found["circular_panel"] is None


def test_taxonomy_script_end_to_end(tmp_path, h5ad_path):
    from scomicsagent import EvalCase, Orchestrator, ScriptedLLM, run_repeats
    from test_core import simulated_team
    a = pd.read_csv  # noqa
    import anndata as ad
    obs = ad.read_h5ad(h5ad_path).obs
    data = tmp_path / "data"; data.mkdir()
    obs.truth.rename("label").rename_axis("barcode").to_csv(data / "syn_labels.csv")
    case_json = data / "syn_case.json"
    case_json.write_text(json.dumps({"name": "syn", "data_path": h5ad_path, "goal": "g",
                                     "labels_csv": str(data / "syn_labels.csv"),
                                     "label_vocab": ["T cell", "NK cell", "B cell", "Monocyte"]}))
    case = EvalCase.from_json(case_json)
    def make(d):
        policy, _ = simulated_team(h5ad_path)
        return Orchestrator(ScriptedLLM(policy), d, verbose=False)
    run_repeats(case, {"sonnet": (make, {"default": "claude-sonnet-5-5"})}, 2, tmp_path / "results" / "syn")
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "benchmarks/failure_taxonomy.py"),
                        "--case", str(case_json), "--results", str(tmp_path / "results")],
                       capture_output=True, text=True, cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    md = (tmp_path / "results" / "failure_taxonomy.md").read_text()
    assert "syn r1 (n=2)" in md and "resolution_walk_down" in md
    per = pd.read_csv(tmp_path / "results" / "failure_taxonomy.csv")
    assert len(per) == 2 and not per["unlabeled_output"].any()


def test_regression_failures_command(tmp_path):
    """`regression.py failures` exits 1 when a fixed failure class reappears in a run."""
    good = tmp_path / "res" / "sonnet" / "rep1" / "case"
    bad = tmp_path / "res" / "sonnet" / "rep2" / "case"
    for d in (good, bad):
        d.mkdir(parents=True)
    (good / "trace.jsonl").write_text(json.dumps(ev_call("load_data", path="x")) + "\n")
    (bad / "trace.jsonl").write_text("\n".join(json.dumps(e) for e in [ev_call("load_data", path="x"),
                                                                        ev_call("load_data", path="y")]) + "\n")
    r = subprocess.run([sys.executable, "-W", "ignore", str(ROOT / "benchmarks/regression.py"), "failures",
                        "--results", str(tmp_path / "res")], capture_output=True, text=True)
    assert r.returncode == 1 and "reload_reset" in r.stdout and "[ok]" in r.stdout
