"""Ablations: plausibility gate passes artifacts; reviewer modes run without (or with) an LLM reviewer."""
import json

from conftest import make_pbmc_like
from scomicsagent import LLMResponse, Orchestrator, ScriptedLLM, ToolCall, Workspace, registry
from scomicsagent.ablation import plausibility_score
from scomicsagent.traps import plant_traps
from test_core import PANEL


def test_plausibility_gate_passes_a_planted_artifact(tmp_path):
    a = make_pbmc_like(n_per_type=400, seed=3)
    a = a[a.obs.truth != "junk"].copy()
    t = plant_traps(a, "truth", None, frac=0.01, seed=0, kinds=("donor_specific",))
    p = tmp_path / "t.h5ad"
    t.write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    for name, k in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("normalize_hvg", {"n_top_genes": 600}),
                    ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 1.0})]:
        registry.call(name, k, ws)
    cl = ws.adata.obs.leiden.astype(str)[ws.adata.obs.trap == "donor_specific"].value_counts().index[0]
    s = plausibility_score(ws.adata, cl, max_frac=0.05)   # "rare" = under 5% of cells
    assert s["passes"] and s["rarity"] > 0 and s["specificity"] > 0.5      # looks like a great rare state
    ev = registry.call("rare_cluster_check", {"cluster_ids": [cl], "batch_key": "pseudo_donor"}, _ws_with_ref(ws))
    assert ev["clusters"][cl]["verdict"] == "donor_specific"                 # evidence sees the artifact


def _ws_with_ref(ws):
    ws.reference = {"T cells": ["CD3D", "CD3E"], "B cells": ["MS4A1", "CD79A"]}
    return ws


def _policy(h5ad, review_calls):
    def policy(system, messages):
        last = messages[-1]["content"]
        if system.startswith("You are the planning agent"):
            return LLMResponse(json.dumps({"steps": [], "acceptance_criteria": []}))
        if system.startswith("You are the execution agent"):
            if isinstance(last, str) and last.startswith("Goal") and "asked for revisions" not in last:
                seq = [("load_data", {"path": h5ad}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                       ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                       ("cluster", {"resolution": 0.3}), ("annotate", {"marker_json": PANEL})]
                return LLMResponse("run", [ToolCall(f"t{i}", n, a) for i, (n, a) in enumerate(seq)], "tool_use")
            return LLMResponse("done")
        if "review agent" in system:
            review_calls.append(system[:40])
            return LLMResponse(json.dumps({"verdict": "approve", "criteria": [], "instructions": ""}))
        return LLMResponse("## report")
    return policy


def test_reviewer_modes(tmp_path, h5ad_path):
    for mode, expect_llm_review in [("none", False), ("scorecard", False), ("judgment_llm", True), ("evidence_llm", True)]:
        calls = []
        res = Orchestrator(ScriptedLLM(_policy(h5ad_path, calls)), tmp_path / mode, verbose=False,
                           reviewer_mode=mode).run(h5ad_path, "annotate")
        assert res.approved, mode
        assert bool(calls) == expect_llm_review, mode
        if mode == "scorecard":
            assert res.reviews[0]["reviewer_mode"] == "scorecard" and res.reviews[0]["blocking"] == []
