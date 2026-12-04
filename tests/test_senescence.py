"""SenLearner agent tools: real senescence passes validation, a QC-confounded trap fails it."""
import json

import pandas as pd
import pytest

from conftest import SEN_SIGNATURE, make_senescence_data
from scomicsagent import LLMResponse, Orchestrator, ScriptedLLM, ToolCall, ToolError, Workspace, registry
from scomicsagent.senescence import score_senescence


def _run_tools(tmp_path, confounded=False):
    p = tmp_path / ("trap.h5ad" if confounded else "sen.h5ad")
    make_senescence_data(confounded=confounded).write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": str(p)}), ("qc_summary", {}), ("normalize_hvg", {"n_top_genes": 300})]:
        registry.call(name, a, ws)
    lab = registry.call("sen_label", {"signature_genes": SEN_SIGNATURE, "cell_type_key": "cell_type",
                                      "sample_key": "sample"}, ws)
    tr = registry.call("sen_train", {}, ws)
    val = registry.call("sen_validate", {"age_key": "age_group"}, ws)
    return ws, lab, tr, val


def test_real_senescence_passes_validation(tmp_path):
    ws, lab, tr, val = _run_tools(tmp_path)
    assert set(lab["trainable_cell_types"]) == {"Hepatocyte", "Kupffer", "Endothelial"}
    assert "not evidence" in tr["caution"]
    assert val["recommended_verdict"] == "approve", val["blocking"]
    assert val["n_checks_tested"] == 5
    assert all(val["checks"][k]["status"] == "pass" for k in val["checks"])
    truth = ws.adata.obs["sen_truth"]
    s = score_senescence(ws.adata, truth)
    assert s["auroc_prob"] > 0.9 and s["recall"] > 0.6
    ex = registry.call("sen_explain", {"cell_type": "Hepatocyte"}, ws)
    assert ex["share_signature_genes"] == 0.0     # signature genes kept out of features by default
    assert any(g.split()[0] in {"IL6", "CXCL1", "CCL2", "SERPINE1", "MMP3", "GDF15", "IGFBP7", "MKI67", "TOP2A", "PCNA", "MCM2"}
               for g in ex["top_genes"])


def test_confounded_trap_fails_validation(tmp_path):
    ws, lab, tr, val = _run_tools(tmp_path, confounded=True)
    # cross-validation still looks excellent: the trap is invisible to CV
    assert max(v["cv_roc_auc"] for v in tr["per_cell_type"].values()) > 0.9
    assert val["recommended_verdict"] == "revise"
    failed = {k for k, v in val["checks"].items() if v["status"] == "fail"}
    # all three independent signals reject the trap (age needs significance, not just direction)
    assert {"heldout_genes", "age_association", "qc_confound"} <= failed, val["checks"]


def test_sen_tools_errors(tmp_path):
    p = tmp_path / "sen.h5ad"
    make_senescence_data(n_per_sample=150).write_h5ad(p)
    ws = Workspace(out_dir=tmp_path)
    registry.call("load_data", {"path": str(p)}, ws)
    with pytest.raises(ToolError, match="must run before"):
        registry.call("sen_label", {"signature_genes": SEN_SIGNATURE, "cell_type_key": "cell_type", "sample_key": "sample"}, ws)
    registry.call("normalize_hvg", {"n_top_genes": 300}, ws)
    with pytest.raises(ToolError, match="not in obs"):
        registry.call("sen_label", {"signature_genes": SEN_SIGNATURE, "cell_type_key": "celltype", "sample_key": "sample"}, ws)
    with pytest.raises(ToolError, match="signature genes found"):
        registry.call("sen_label", {"signature_genes": ["NOPE1", "NOPE2"], "cell_type_key": "cell_type", "sample_key": "sample"}, ws)


def test_senescence_mode_orchestrator(tmp_path):
    p = tmp_path / "sen.h5ad"
    make_senescence_data().write_h5ad(p)

    def policy(system, messages):
        last = messages[-1]["content"]
        if system.startswith("You are the planning agent for a senescence"):
            return LLMResponse(json.dumps({"cell_type_key": "cell_type", "sample_key": "sample", "age_key": "age_group",
                                           "steps": [], "acceptance_criteria": ["sen_validate passes"]}))
        if system.startswith("You are the execution agent for a SenLearner"):
            if isinstance(last, str) and last.startswith("Goal"):
                seq = [("load_data", {"path": str(p)}), ("qc_summary", {}), ("normalize_hvg", {"n_top_genes": 300}),
                       ("sen_label", {"signature_genes": SEN_SIGNATURE, "cell_type_key": "cell_type", "sample_key": "sample"}),
                       ("sen_train", {}), ("sen_validate", {"age_key": "age_group"})]
                return LLMResponse("Running.", [ToolCall(f"t{i}", n, a) for i, (n, a) in enumerate(seq)], "tool_use")
            return LLMResponse("Done: calls validated.")
        if system.startswith("You review a SenLearner"):
            ev = json.loads(last.split("Evidence log (most recent last):\n", 1)[1])
            v = json.loads([e for e in ev if e["tool"] == "sen_validate"][-1]["output"])
            return LLMResponse(json.dumps({"verdict": v["recommended_verdict"], "blocking": v["blocking"], "criteria": [],
                                           "instructions": ""}))
        if system.startswith("You write the report for a senescence"):
            return LLMResponse("## Summary\nok")
        raise AssertionError(system[:60])

    res = Orchestrator(ScriptedLLM(policy), tmp_path / "out", verbose=False, mode="senescence").run(
        str(p), "Find senescent cells and validate them.")
    assert res.approved and (tmp_path / "out" / "processed.h5ad").exists()
