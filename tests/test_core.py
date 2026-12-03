import json

import pytest

from scomicsagent import (LLMResponse, Orchestrator, ScriptedLLM, ToolAgent, ToolCall, ToolError,
                     Workspace, extract_json, registry)

PANEL = json.dumps({"T cell": ["CD3D", "CD3E", "IL7R", "TRAC"], "NK cell": ["NKG7", "GNLY", "KLRD1"],
                    "B cell": ["MS4A1", "CD79A", "CD79B"], "Monocyte": ["CD14", "LYZ", "S100A8"]})


def tc(name, i, **inp):
    return ToolCall(id=f"t{i}", name=name, input=inp)


# ----------------------------------------------------------------- tools

def test_schemas_are_generated_from_signatures():
    specs = {s["name"]: s for s in registry.specs()}
    assert {"load_data", "qc_summary", "filter_cells", "cluster", "annotate"} <= set(specs)
    f = specs["filter_cells"]["input_schema"]
    assert f["properties"]["max_pct_mt"]["type"] == "number"
    assert f["properties"]["min_genes"]["type"] == "integer"
    assert specs["load_data"]["input_schema"]["required"] == ["path"]


def test_registry_rejects_bad_args_and_wrong_order(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    with pytest.raises(ToolError, match="No dataset loaded"):
        registry.call("qc_summary", {}, ws)
    registry.call("load_data", {"path": h5ad_path}, ws)
    with pytest.raises(ToolError, match="Unexpected arguments"):
        registry.call("qc_summary", {"bogus": 1}, ws)
    with pytest.raises(ToolError, match="must run before"):
        registry.call("cluster", {}, ws)


def test_full_tool_pipeline_recovers_cell_types(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    registry.call("load_data", {"path": h5ad_path}, ws)
    qc = registry.call("qc_summary", {"mito_prefix": "MT-"}, ws)
    assert qc["n_mito_genes"] == 5
    filt = registry.call("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}, ws)
    assert filt["cells_after"] == 1000  # all 60 junk cells removed, real cells kept
    registry.call("normalize_hvg", {"n_top_genes": 500}, ws)
    registry.call("embed", {"n_pcs": 20}, ws)
    cl = registry.call("cluster", {"resolution": 0.3}, ws)
    assert 3 <= cl["n_clusters"] <= 8
    ann = registry.call("annotate", {"marker_json": PANEL}, ws)
    called = {v["cell_type"] for v in ann["calls"].values()}
    assert {"T cell", "B cell", "Monocyte", "NK cell"} <= called
    # agreement with ground truth
    obs = ws.adata.obs
    assert (obs["cell_type"].astype(str) == obs["truth"].astype(str)).mean() > 0.95
    assert registry.call("plot_umap", {"color": "cell_type"}, ws)["saved"].endswith(".png")


# ----------------------------------------------------------------- agent loop

def test_agent_recovers_from_tool_error(tmp_path, h5ad_path):
    llm = ScriptedLLM([
        LLMResponse("Loading.", [tc("load_data", 1, path="/nope.h5ad")], "tool_use"),
        LLMResponse("Path was wrong, retrying.", [tc("load_data", 2, path=h5ad_path)], "tool_use"),
        LLMResponse("Loaded 1060 cells."),
    ])
    ws = Workspace(out_dir=tmp_path)
    res = ToolAgent("executor", llm, "sys", registry, max_steps=5).run("load it", ws)
    assert res.final_text == "Loaded 1060 cells." and res.tool_calls == 2 and not res.hit_step_limit
    first_result = llm.calls[1]["messages"][-1]["content"][0]
    assert first_result["is_error"] and "Path not found" in first_result["content"]
    assert ws.adata.n_obs == 1060


def test_agent_enforces_tool_allowlist_and_step_limit(tmp_path, h5ad_path):
    loop = lambda s, m: LLMResponse("again", [tc("load_data", len(m), path=h5ad_path)], "tool_use")
    agent = ToolAgent("reviewer", ScriptedLLM(loop), "sys", registry, ["inspect_state"], max_steps=3)
    res = agent.run("x", Workspace(out_dir=tmp_path))
    assert res.hit_step_limit
    err = res.messages[2]["content"][0]
    assert err["is_error"] and "not available to reviewer" in err["content"]


def test_extract_json_handles_fences():
    assert extract_json('Sure:\n```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert extract_json('{"verdict": "approve"} trailing') == {"verdict": "approve"}


# ----------------------------------------------------------------- multi-agent

def simulated_team(h5ad_path):
    """A rule-based stand-in for the LLM that plays each role, so the whole
    Planner -> Executor <-> Reviewer -> Writer workflow runs offline.
    The executor deliberately over-clusters first so the reviewer must reject."""
    state = {"rounds": 0}

    def policy(system, messages):
        last = messages[-1]["content"]
        n = len(messages)
        if system.startswith("You are the planning agent"):
            return LLMResponse(json.dumps({
                "species": "human", "mito_prefix": "MT-",
                "steps": [{"tool": t, "why": "", "params_hint": {}} for t in
                          ["load_data", "qc_summary", "filter_cells", "normalize_hvg", "embed",
                           "cluster", "annotate"]],
                "acceptance_criteria": ["keeps >=70% of cells", "2-12 clusters",
                                        "no cluster under 2% of cells"]}))
        if system.startswith("You are the execution agent"):
            if isinstance(last, str) and last.startswith("Goal") and "asked for revisions" not in last:
                state["rounds"] += 1
                seq = [("load_data", {"path": h5ad_path}), ("qc_summary", {"mito_prefix": "MT-"}),
                       ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                       ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                       ("cluster", {"resolution": 3.0})]
                return LLMResponse("Running pipeline.", [tc(nm, i, **a) for i, (nm, a) in enumerate(seq)], "tool_use")
            if isinstance(last, str) and "asked for revisions" in last:
                state["rounds"] += 1
                return LLMResponse("Re-clustering coarser.", [tc("cluster", 100, resolution=0.3),
                                                              tc("annotate", 101, marker_json=PANEL)], "tool_use")
            return LLMResponse("Done.")
        if system.startswith("You are the review agent"):
            ev = json.loads(last.split("Evidence log (most recent last):\n", 1)[1])
            cl = [json.loads(e["output"]) for e in ev if e["tool"] == "cluster"][-1]
            ok = cl["n_clusters"] <= 12 and cl["smallest_cluster_frac"] >= 0.02
            return LLMResponse(json.dumps({
                "verdict": "approve" if ok else "revise",
                "criteria": [{"criterion": "2-12 clusters", "pass": ok, "evidence": str(cl["n_clusters"])}],
                "instructions": "" if ok else "Over-split: re-cluster at resolution ~0.3 and annotate."}))
        if system.startswith("You write the final report"):
            return LLMResponse("## Summary\nApproved after revision.")
        raise AssertionError(system[:40])

    return policy, state


def test_orchestrator_review_loop_forces_revision(tmp_path, h5ad_path):
    policy, state = simulated_team(h5ad_path)
    res = Orchestrator(ScriptedLLM(policy), tmp_path / "out", max_rounds=3, verbose=False).run(
        h5ad_path, "Cluster and annotate")
    assert res.approved
    assert [r["verdict"] for r in res.reviews] == ["revise", "approve"]
    assert state["rounds"] == 2
    files = {p.name for p in (tmp_path / "out").iterdir()}
    assert {"report.md", "plan.json", "reviews.json", "trace.jsonl", "processed.h5ad",
            "umap_leiden.png", "umap_cell_type.png"} <= files
    kinds = {json.loads(l)["kind"] for l in (tmp_path / "out" / "trace.jsonl").read_text().splitlines()}
    assert {"plan", "tool_call", "tool_result", "review", "done"} <= kinds


# ----------------------------------------------------------------- invariants + eval

def test_invariants_flag_overclustering_and_strict_qc(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    registry.call("load_data", {"path": h5ad_path}, ws)
    registry.call("qc_summary", {}, ws)
    strict = registry.call("filter_cells", {"min_genes": 100, "max_genes": 200, "max_pct_mt": 15.0}, ws)
    assert any("QC removed" in v for v in strict["invariant_violations"])
    assert registry.get("filter_cells").modality == "rna"
    assert "find_markers" in registry.names("rna") and "find_markers" not in registry.names("atac")


def test_cluster_invariant_and_eval_scores(tmp_path, h5ad_path):
    from scomicsagent import EvalCase, score
    from scomicsagent.evaluate import load_truth
    import anndata as ad
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20})]:
        registry.call(name, a, ws)
    over = registry.call("cluster", {"resolution": 8.0}, ws)
    assert "invariant_violations" in over or over["n_clusters"] > 12
    registry.call("cluster", {"resolution": 0.3}, ws)
    registry.call("annotate", {"marker_json": PANEL}, ws)

    raw = ad.read_h5ad(h5ad_path)
    case = EvalCase("synthetic", h5ad_path, "x", truth_key="truth", ignore_labels=["junk"])
    truth = load_truth(case, raw.obs_names, raw.obs)
    s = score(ws.adata, truth, n_published=len(truth))
    assert s["retention"] == 1.0 and s["ari"] > 0.9 and s["label_accuracy"] > 0.95
    # CSV answer key with plural / case differences still maps
    csv = tmp_path / "labels.csv"
    truth.str.upper().add("S").rename("label").rename_axis("barcode").to_csv(csv)
    s2 = score(ws.adata, load_truth(EvalCase("c", h5ad_path, "x", labels_csv=str(csv)), raw.obs_names))
    assert s2["label_accuracy"] > 0.95


def test_benchmark_runs_full_workflow(tmp_path, h5ad_path):
    from scomicsagent import EvalCase, run_benchmark
    policy, _ = simulated_team(h5ad_path)
    case = EvalCase("synthetic_pbmc", h5ad_path, "Cluster and annotate", truth_key="truth",
                    ignore_labels=["junk"])
    df = run_benchmark([case], lambda d: Orchestrator(ScriptedLLM(policy), d, verbose=False),
                       tmp_path / "bench")
    row = df.iloc[0]
    assert row.approved and row.review_rounds == 2 and row.label_accuracy > 0.95
    assert (tmp_path / "bench" / "scores.csv").exists()


# ----------------------------------------------------------------- regressions from the first real run

def test_markers_use_lognorm_not_scaled(tmp_path, h5ad_path):
    import numpy as np
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                    ("cluster", {"resolution": 0.3})]:
        registry.call(name, a, ws)
    X = ws.adata.X
    assert (X.data if hasattr(X, "data") else X).min() >= 0  # X was not scaled in place
    m = registry.call("find_markers", {}, ws)["markers"]
    assert not any("nan" in genes for genes in m.values())
    tops = {genes.split()[0].split("(")[0] for genes in m.values()}
    assert tops & {"CD3D", "CD3E", "IL7R", "TRAC", "MS4A1", "CD79A", "CD79B", "CD14", "LYZ",
                   "S100A8", "FCGR3A", "NKG7", "GNLY", "KLRD1"}


def test_reload_and_processed_input_are_refused(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    registry.call("load_data", {"path": h5ad_path}, ws)
    with pytest.raises(ToolError, match="already loaded"):
        registry.call("load_data", {"path": h5ad_path}, ws)
    for name, a in [("qc_summary", {}), ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500})]:
        registry.call(name, a, ws)
    out = registry.call("save_data", {"filename": "proc.h5ad"}, ws)["saved"]
    with pytest.raises(ToolError, match="raw counts"):
        registry.call("load_data", {"path": out, "reload": True}, ws)
    assert registry.call("inspect_state", {}, ws)["source_path"] == h5ad_path


def test_benchmark_survives_missing_output(tmp_path, h5ad_path):
    from scomicsagent import EvalCase, run_benchmark
    from scomicsagent.orchestrator import RunResult
    class NoOutput:
        def __init__(self, d): self.d = d
        def run(self, path, goal):
            return RunResult({}, [], False, "", self.d, {"input": 0, "output": 0})
    case = EvalCase("x", h5ad_path, "g", truth_key="truth")
    df = run_benchmark([case], NoOutput, tmp_path / "b")
    assert "error" in df.columns and not df.iloc[0].approved


def test_label_matching_handles_agent_naming():
    import pandas as pd
    from scomicsagent.evaluate import map_labels
    truth = {"CD4 T cells", "CD8 T cells", "CD14+ Monocytes", "FCGR3A+ Monocytes", "B cells",
             "NK cells", "Dendritic cells", "Megakaryocytes"}
    pred = pd.Series(["CD4 T", "CD4 T naive", "CD4 T memory", "CD8 T cell", "CD14 monocyte",
                      "FCGR3A monocyte", "B cell", "NK cell", "Dendritic cell", "Platelet",
                      "Unresolved (NK cell?)", "Hepatocyte", "Memory CD4 T", "Naive CD4+ T cells",
                      "CD14+ classical monocyte", "Effector CD8 T", "T cell",
                      "CD14 Mono", "FCGR3A Mono", "pDC", "Mk", "NK"])
    got = list(map_labels(pred, truth, {}))
    assert got == ["CD4 T cells", "CD4 T cells", "CD4 T cells", "CD8 T cells", "CD14+ Monocytes",
                   "FCGR3A+ Monocytes", "B cells", "NK cells", "Dendritic cells", "Megakaryocytes",
                   "Unresolved (NK cell?)", "Hepatocyte", "CD4 T cells", "CD4 T cells",
                   "CD14+ Monocytes", "CD8 T cells", "T cell",
                   "CD14+ Monocytes", "FCGR3A+ Monocytes", "pDC", "Megakaryocytes", "NK cells"]


def test_sparse_array_getnnz_shim():
    import numpy as np
    import scipy.sparse as sp
    import scomicsagent  # noqa: F401  (applies the patch)
    a = sp.csr_array(np.array([[1, 0, 2], [0, 0, 3]]))
    assert list(a.getnnz(axis=1)) == [2, 1] and list(a.getnnz(axis=0)) == [1, 0, 2] and a.getnnz() == 3


def test_embed_on_large_dataset(tmp_path):
    """>4k cells takes scanpy's approximate-neighbors path (the one that broke on a real run)."""
    from conftest import make_pbmc_like
    p = tmp_path / "big.h5ad"
    make_pbmc_like(n_per_type=1200).write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": str(p)}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {}), ("cluster", {"resolution": 0.3})]:
        registry.call(name, a, ws)
    assert ws.adata.n_obs == 4800 and "X_umap" in ws.adata.obsm


def test_cache_breakpoints_do_not_mutate_transcript():
    from scomicsagent.llm import with_cache_breakpoints
    msgs = [{"role": "user", "content": "go"},
            {"role": "assistant", "content": [{"type": "tool_use", "id": "t", "name": "x", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "{}"}]}]
    tools = registry.specs()
    sys_b, m2, t2 = with_cache_breakpoints("SYS", msgs, tools)
    assert sys_b[0]["cache_control"] == {"type": "ephemeral"} and sys_b[0]["text"] == "SYS"
    assert t2[-1]["cache_control"] and "cache_control" not in tools[-1]
    assert m2[-1]["content"][-1]["cache_control"] and "cache_control" not in msgs[-1]["content"][-1]
    _, m3, _ = with_cache_breakpoints("S", [{"role": "user", "content": "hi"}], None)
    assert m3[0]["content"] == [{"type": "text", "text": "hi", "cache_control": {"type": "ephemeral"}}]


def test_cluster_output_compact_when_many_clusters(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20})]:
        registry.call(name, a, ws)
    many = registry.call("cluster", {"resolution": 20.0}, ws)
    assert many["n_clusters"] > 20 and isinstance(many["sizes"], str)
    m = registry.call("find_markers", {"n_genes": 50}, ws)["markers"]
    assert all(len(v.split()) <= 10 for v in m.values())


def _two_donor_ws(tmp_path):
    from conftest import make_two_donor
    p = tmp_path / "two.h5ad"
    if not p.exists():
        make_two_donor().write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    out = registry.call("load_data", {"path": str(p)}, ws)
    assert out["possible_batch_columns"]["donor_id"] == 2
    for name, a in [("qc_summary", {}), ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20})]:
        registry.call(name, a, ws)
    return ws


def _ari(ws):
    from sklearn.metrics import adjusted_rand_score
    registry.call("cluster", {"resolution": 0.3}, ws)
    return adjusted_rand_score(ws.adata.obs.truth, ws.adata.obs.leiden)


def test_integration_methods_on_separated_donors(tmp_path):
    """Donors fully separated in PCA: each cell type splits by donor without correction.
    MNN should fix it; methods that can't are flagged by the invariant; bbknn's mixing
    score is marked as not meaningful."""
    raw = _ari(_two_donor_ws(tmp_path))
    res = {}
    for m in ["harmony", "mnn", "combat", "scanorama", "bbknn"]:
        ws = _two_donor_ws(tmp_path)
        h = registry.call("integrate", {"batch_key": "donor_id", "method": m}, ws)
        res[m] = (h, _ari(ws))
        assert ws.adata.uns["integration"]["method"] == m
    h, ari = res["mnn"]
    assert ari > 0.95 and ari > raw + 0.3 and h["mixing_after"] > 0.4 and sum(h["mnn_pairs_per_batch"].values()) > 0
    assert "invariant_violations" in res["combat"][0]          # combat can't fix separated batches
    assert "mixing_caveat" in res["bbknn"][0] and "invariant_violations" not in res["bbknn"][0]
    assert "fallback" in res["harmony"][0]                      # default Harmony made no correction
    assert res["scanorama"][1] > raw


def test_integrate_switching_and_errors(tmp_path):
    ws = _two_donor_ws(tmp_path)
    registry.call("integrate", {"batch_key": "donor_id", "method": "combat"}, ws)
    registry.call("integrate", {"batch_key": "donor_id", "method": "mnn"}, ws)  # reuses uncorrected PCA
    assert _ari(ws) > 0.95
    assert registry.call("inspect_state", {}, ws)["integration"]["method"] == "mnn"
    with pytest.raises(ToolError, match="Unknown method"):
        registry.call("integrate", {"batch_key": "donor_id", "method": "seurat"}, ws)
    with pytest.raises(ToolError, match="Candidate batch columns"):
        registry.call("integrate", {"batch_key": "nope"}, ws)
    registry.call("embed", {"n_pcs": 20}, ws)   # fresh embedding clears old correction
    assert "integration" not in ws.adata.uns and "X_pca_mnn" not in ws.adata.obsm


def test_refine_clusters_splits_merged_types(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                    ("cluster", {"resolution": 0.3})]:
        registry.call(name, a, ws)
    # simulate an under-clustered result: T and NK cells share cluster "0", B and Mono share "1"
    merge = {"T cell": "0", "NK cell": "0", "B cell": "1", "Monocyte": "1"}
    ws.adata.obs["leiden"] = ws.adata.obs.truth.astype(str).map(merge).astype("category")
    ann = registry.call("annotate", {"marker_json": PANEL}, ws)
    acc_before = (ws.adata.obs.cell_type.astype(str) == ws.adata.obs.truth.astype(str)).mean()
    assert acc_before < 0.6
    r = registry.call("refine_clusters", {"cluster_ids": ["0", "1"], "resolution": 0.3}, ws)
    assert set(r["split"]) == {"0", "1"} and r["n_clusters"] >= 4
    assert "cell_type" in ws.adata.obs and ws.adata.uns.get("labels_stale")        # parent labels kept
    assert "predate the last refine_clusters" in registry.call("inspect_state", {}, ws)["warning"]
    labels = set(ws.adata.obs.leiden.astype(str))
    assert all(l.startswith(("0,", "1,")) for l in labels)          # each split separately
    for sub, g in ws.adata.obs.groupby("leiden", observed=True):    # children stay within parent
        assert set(g.truth.astype(str)) <= ({"T cell", "NK cell"} if sub.startswith("0,") else {"B cell", "Monocyte"})
    registry.call("annotate", {"marker_json": PANEL}, ws)
    acc_after = (ws.adata.obs.cell_type.astype(str) == ws.adata.obs.truth.astype(str)).mean()
    assert acc_after > 0.95 and not ws.adata.uns.get("labels_stale")
    with pytest.raises(ToolError, match="Unknown cluster ids"):
        registry.call("refine_clusters", {"cluster_ids": ["999"]}, ws)


def test_annotate_requires_panel_and_flags_off_vocab_labels(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path, allowed_labels=["T cell", "NK cell", "B cell", "Monocyte"])
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}),
                    ("filter_cells", {"min_genes": 100, "max_pct_mt": 15.0}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                    ("cluster", {"resolution": 0.3})]:
        registry.call(name, a, ws)
    with pytest.raises(ToolError, match="Pass marker_json.*T cell"):
        registry.call("annotate", {}, ws)
    ok = registry.call("annotate", {"marker_json": PANEL}, ws)
    assert "labels_outside_allowed" not in ok and "invariant_violations" not in ok
    off = json.dumps({"T cell": ["CD3D", "CD3E"], "Natural killer": ["NKG7", "GNLY"],
                      "B cell": ["MS4A1", "CD79A"], "Mast cell": ["CD14", "LYZ"]})
    r = registry.call("annotate", {"marker_json": off}, ws)
    assert set(r["labels_outside_allowed"]) == {"Natural killer", "Mast cell"}
    assert set(r["allowed_labels_without_markers"]) == {"NK cell", "Monocyte"}
    assert any("not in the allowed list" in v for v in r["invariant_violations"])


# ----------------------------------------------------------------- sc-best-practices tools

def _prep(tmp_path, h5ad_path, upto="qc_summary"):
    ws = Workspace(out_dir=tmp_path)
    steps = [("load_data", {"path": h5ad_path}), ("qc_summary", {})]
    for name, a in steps:
        registry.call(name, a, ws)
    return ws


def test_qc_filter_mad_removes_low_quality(tmp_path, h5ad_path):
    ws = _prep(tmp_path, h5ad_path)
    r = registry.call("qc_filter_mad", {"min_cells": 3}, ws)
    obs = ws.adata.obs
    assert (obs.truth == "junk").sum() == 0                    # all 60 junk cells gone
    assert r["cells_after"] >= 950 and sum(r["removed_by_rule"].values()) >= 60
    assert "filter_cells" in ws.history                         # downstream requirements satisfied


def test_detect_doublets_and_order(tmp_path):
    from conftest import make_two_donor
    p = tmp_path / "two.h5ad"
    make_two_donor().write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("qc_filter_mad", {"batch_key": "donor_id", "min_cells": 3})]:
        registry.call(name, a, ws)
    d = registry.call("detect_doublets", {"batch_key": "donor_id"}, ws)
    assert set(d["rate_per_batch"]) == {"A", "B"} and 0 <= d["doublet_rate"] < 0.3
    assert "predicted_doublet" in ws.adata.obs
    registry.call("normalize_hvg", {"n_top_genes": 500}, ws)
    with pytest.raises(ToolError, match="before normalize_hvg"):
        registry.call("detect_doublets", {}, ws)


def test_gene_selection_options_and_median_target(tmp_path, h5ad_path):
    import numpy as np
    for method in ["deviance", "pearson_residuals", "seurat"]:
        ws = _prep(tmp_path, h5ad_path)
        registry.call("qc_filter_mad", {"min_cells": 3}, ws)
        r = registry.call("normalize_hvg", {"gene_selection": method, "n_top_genes": 300}, ws)
        assert r["n_selected_genes"] == 300
        markers = {"CD3D", "MS4A1", "CD14", "NKG7", "LYZ", "GNLY", "CD79A"}
        assert markers & set(ws.adata.var_names[ws.adata.var.highly_variable]), method
    counts = np.asarray(ws.adata.layers["counts"].sum(1)).ravel()
    assert r["target_sum"] == round(float(np.median(counts)))


def test_cluster_scan_and_marker_table_flags_bad_label(tmp_path, h5ad_path):
    ws = _prep(tmp_path, h5ad_path)
    for name, a in [("qc_filter_mad", {"min_cells": 3}), ("normalize_hvg", {"n_top_genes": 500}),
                    ("embed", {"n_pcs": 20})]:
        registry.call(name, a, ws)
    scan = registry.call("cluster_scan", {"resolutions": ["0.1", "0.5", "2.0"]}, ws)["scan"]
    assert set(scan) == {"0.1", "0.5", "2"} and scan["2"]["n_clusters"] >= scan["0.1"]["n_clusters"]
    registry.call("cluster", {"resolution": 0.3}, ws)
    registry.call("annotate", {"marker_json": PANEL}, ws)
    good = registry.call("marker_table", {"marker_json": PANEL}, ws)
    assert good["flagged_clusters"] == []
    # sabotage one label: call the B-cell cluster "T cell"
    b_cl = ws.adata.obs.loc[ws.adata.obs.cell_type == "B cell", "leiden"].iloc[0]
    ws.adata.obs["cell_type"] = ws.adata.obs["cell_type"].astype(str)
    ws.adata.obs.loc[ws.adata.obs.leiden == b_cl, "cell_type"] = "T cell"
    bad = registry.call("marker_table", {"marker_json": PANEL}, ws)
    assert bad["flagged_clusters"] == [str(b_cl)] and "B cell" in bad["clusters"][str(b_cl)]["flag"]


def test_unlabeled_output_scores_zero(tmp_path, h5ad_path):
    import anndata as ad
    from scomicsagent import EvalCase, score
    from scomicsagent.evaluate import load_truth
    a = ad.read_h5ad(h5ad_path)
    case = EvalCase("x", h5ad_path, "g", truth_key="truth")
    s = score(a, load_truth(case, a.obs_names, a.obs))
    assert s["label_accuracy"] == 0.0 and s["macro_f1"] == 0.0 and "no cell_type" in s["error"]


def test_quality_report_separates_good_and_bad_results(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path, allowed_labels=["T cell", "NK cell", "B cell", "Monocyte"])
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                    ("cluster", {"resolution": 0.3}), ("annotate", {"marker_json": PANEL})]:
        registry.call(name, a, ws)
    good = registry.call("quality_report", {}, ws)
    assert good["recommended_verdict"] == "approve" and good["metrics"]["marker_supported_frac"] > 0.95
    assert 0.9 < good["metrics"]["retention"] <= 1.0
    # wrong labels on two clusters -> blocking
    obs = ws.adata.obs
    obs["cell_type"] = obs["cell_type"].astype(str)
    b = obs.loc[obs.cell_type == "B cell", "leiden"].iloc[0]
    m = obs.loc[obs.cell_type == "Monocyte", "leiden"].iloc[0]
    obs.loc[obs.leiden == b, "cell_type"] = "T cell"
    obs.loc[obs.leiden == m, "cell_type"] = "NK cell"
    bad = registry.call("quality_report", {}, ws)
    assert bad["recommended_verdict"] == "revise"
    assert any("backed by their markers" in x for x in bad["blocking"])
    assert set(bad["metrics"]["unsupported_clusters"]) == {str(b), str(m)}
    # off-vocabulary label -> blocking
    obs.loc[obs.leiden == b, "cell_type"] = "Mast cell"
    assert any("outside the allowed" in x for x in registry.call("quality_report", {}, ws)["blocking"])


def test_quality_report_flags_missing_and_stale_labels(tmp_path, h5ad_path):
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 0.3})]:
        registry.call(name, a, ws)
    assert "no cell_type labels" in registry.call("quality_report", {}, ws)["blocking"][0]
    registry.call("annotate", {"marker_json": PANEL}, ws)
    registry.call("refine_clusters", {"cluster_ids": ["0"]}, ws)
    assert any("predate" in x for x in registry.call("quality_report", {}, ws)["blocking"])
