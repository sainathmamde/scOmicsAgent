"""Reward-guided selection: offline best-of-k math and the online BestOfN wrapper."""
import json

import pandas as pd

from scomicsagent import LLMResponse, Orchestrator, ScriptedLLM, ToolCall, run_benchmark, EvalCase
from scomicsagent.selection import BestOfN, offline_best_of_n
from test_core import PANEL


def test_offline_best_of_n_math():
    df = pd.DataFrame({"case": "c", "setup": "s", "accuracy": [0.6, 0.9, 0.8], "reward": [0.1, 0.9, 0.5]})
    r = offline_best_of_n(df).set_index("k")
    assert r.loc[1, "selected"] == r.loc[1, "random"] == round((0.6 + 0.9 + 0.8) / 3, 4)
    assert r.loc[3, "selected"] == 0.9 and r.loc[3, "oracle"] == 0.9 and r.loc[3, "share_of_oracle_gain"] == 1.0
    # k=2 subsets: (0.6,0.9)->0.9, (0.6,0.8)->0.8, (0.9,0.8)->0.9
    assert abs(r.loc[2, "selected"] - (0.9 + 0.8 + 0.9) / 3) < 1e-4


def _policy(h5ad, panel):
    def policy(system, messages):
        last = messages[-1]["content"]
        if system.startswith("You are the planning agent"):
            return LLMResponse(json.dumps({"steps": [], "acceptance_criteria": []}))
        if system.startswith("You are the execution agent"):
            if isinstance(last, str) and last.startswith("Goal") and "asked for revisions" not in last:
                seq = [("load_data", {"path": h5ad}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                       ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}),
                       ("cluster", {"resolution": 0.3}), ("annotate", {"marker_json": panel})]
                return LLMResponse("run", [ToolCall(f"t{i}", n, a) for i, (n, a) in enumerate(seq)], "tool_use")
            return LLMResponse("done")
        if system.startswith("You are the review agent"):
            return LLMResponse(json.dumps({"verdict": "approve", "criteria": [], "instructions": ""}))
        return LLMResponse("## report")
    return policy


def test_best_of_n_keeps_highest_reward_candidate(tmp_path, h5ad_path):
    # candidate 1 uses a wrong panel (B and Monocyte markers swapped); candidate 2 the right one
    wrong = json.dumps({"T cell": ["CD3D", "CD3E"], "NK cell": ["NKG7", "GNLY"],
                        "B cell": ["CD14", "LYZ"], "Monocyte": ["MS4A1", "CD79A"]})
    panels = iter([wrong, PANEL, wrong])
    make = lambda d: Orchestrator(ScriptedLLM(_policy(h5ad_path, next(panels))), d, verbose=False)
    # independent reference markers (stand-in for PanglaoDB): what the field says each type expresses
    ref = {"T cells": ["CD3D", "CD3E", "IL7R", "TRAC"], "NK cells": ["NKG7", "GNLY", "KLRD1"],
           "B cells": ["MS4A1", "CD79A", "CD79B"], "Monocytes": ["CD14", "LYZ", "S100A8"]}
    case = EvalCase("syn", h5ad_path, "g", truth_key="truth", ignore_labels=["junk"],
                    label_vocab=["T cell", "NK cell", "B cell", "Monocyte"])
    df = run_benchmark([case], lambda d: BestOfN(make, d, n=3, reference=ref), tmp_path / "b")
    sel = json.loads((tmp_path / "b" / "syn" / "selection.json").read_text())
    rewards = [c["reward"] for c in sel["candidates"]]
    assert sel["kept"] == 2 and rewards[1] > rewards[0] and rewards[1] > rewards[2]
    assert df.iloc[0].label_accuracy > 0.95          # the kept result is the correct one
    assert len((tmp_path / "b" / "syn" / "trace.jsonl").read_text().splitlines()) > 20  # all candidates' traces


def test_swapped_panel_scores_perfect_without_reference_but_not_with_it(tmp_path, h5ad_path):
    """Documents the circularity: own-panel marker support can't see a swapped panel; the reference can."""
    from scomicsagent import Workspace, registry
    from scomicsagent.reward import compute_reward
    wrong = {"T cell": ["CD3D", "CD3E"], "NK cell": ["NKG7", "GNLY"], "B cell": ["CD14", "LYZ"], "Monocyte": ["MS4A1", "CD79A"]}
    ws = Workspace(out_dir=tmp_path)
    for name, a in [("load_data", {"path": h5ad_path}), ("qc_summary", {}), ("qc_filter_mad", {"min_cells": 3}),
                    ("normalize_hvg", {"n_top_genes": 500}), ("embed", {"n_pcs": 20}), ("cluster", {"resolution": 0.3}),
                    ("annotate", {"marker_json": json.dumps(wrong)})]:
        registry.call(name, a, ws)
    ref = {"T cells": ["CD3D", "CD3E", "IL7R"], "NK cells": ["NKG7", "GNLY", "KLRD1"],
           "B cells": ["MS4A1", "CD79A", "CD79B"], "Monocytes": ["CD14", "LYZ", "S100A8"]}
    no_ref = compute_reward(ws.adata, wrong, None, 1060, n_boot=2)
    with_ref = compute_reward(ws.adata, wrong, None, 1060, n_boot=2, reference=ref)
    assert no_ref["components"]["marker_support"] == 1.0           # fooled
    assert with_ref["components"]["marker_support"] < 0.6           # caught
    assert with_ref["flags"] and with_ref["reward"] < no_ref["reward"] - 0.15
