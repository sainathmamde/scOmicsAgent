"""Multi-agent workflow: Planner -> Executor <-> Reviewer -> Writer.

- Planner: no tools. Turns the user's goal plus a dataset preview into a JSON plan.
- Executor: tool-using agent with every analysis tool. Carries out the plan.
- Reviewer: read-only tools. Checks results against explicit acceptance criteria
  and either approves or sends concrete revision instructions back.
- Writer: no tools. Writes a methods-and-results report from the evidence log.

The Executor/Reviewer loop runs until approval or `max_rounds`. Every tool
result is passed to the Reviewer and Writer as evidence, so the report only
states numbers that a tool actually produced.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from .agent import Tracer, ToolAgent, extract_json
from .tools import Workspace, registry

PLANNER_SYSTEM = """You are the planning agent in a single-cell RNA-seq analysis team.
Given a user goal and a dataset preview, write a short analysis plan.
Available executor tools: {tools}.
Reply with ONLY a JSON object:
{{"species": "human|mouse|unknown", "mito_prefix": "MT- or mt-",
  "steps": [{{"tool": "<tool name>", "why": "<one line>", "params_hint": {{...}}}}],
  "acceptance_criteria": ["<checkable criterion>", ...]}}
If the preview shows a donor/sample/batch column with several values, plan an integrate step
(Harmony) after embed and before cluster, and add a batch-mixing criterion.
Acceptance criteria must be checkable from tool outputs (e.g. "keeps >=70% of cells",
"no cluster under 0.5% of cells", "every cluster annotated with margin >= 0.3").
Do not require the number of clusters to equal the number of expected cell types: several
clusters may share a label, and purer clusters annotate more accurately."""

EXECUTOR_SYSTEM = """You are the execution agent in a single-cell analysis team. You act only
through the provided tools. Follow the plan, but use tool outputs to choose parameters:
load the raw data once and never reload it or any output file (reloading discards all
progress). Follow single-cell best practice: qc_filter_mad (per sample if a sample column exists)
rather than fixed thresholds; detect_doublets per sample before normalize_hvg; normalize_hvg with
deviance gene selection; cluster_scan to compare resolutions before choosing one; pick QC thresholds from the qc_summary quantiles rather than defaults. Annotation labels whole
clusters, so a cluster that mixes two cell types mislabels the minority completely: prefer more,
purer clusters over matching the number of expected cell types, and use refine_clusters on any
cluster whose annotation is low-confidence or whose markers suggest two types. Annotate from more
than one line of evidence: reference_marker_scores gives unbiased database candidates per cluster;
transfer_labels (if a labeled reference dataset is given) and celltypist_annotate (immune/blood
models) give independent calls; compare_annotations shows where sources disagree. Inspect those
clusters with marker_table, then commit labels with annotate (marker panel) or label_clusters.
Several clusters may share one label; if load_data reports
possible_batch_columns (donor, sample, batch), run integrate after embed and before cluster, and re-cluster at a
different resolution if clusters look over- or under-split. If a tool returns an error,
read it and fix the call. When finished, reply with a short summary of what you did and
the key numbers, and do not call further tools."""

REVIEWER_SYSTEM = """You are the review agent in a single-cell analysis team. Your verdict must be
evidence-based and calibrated: approve good results, reject results whose labels are likely wrong.
1. Call quality_report first. It splits issues into BLOCKING and ADVISORY.
2. Verdict rule: approve if quality_report has no blocking issues, unless you find a clear, specific
   error in the evidence log that it missed (e.g. the wrong mito prefix, or a step skipped that the
   plan required for correctness). Do NOT reject for advisory issues, stylistic choices, or thresholds
   you would have set differently: list those in instructions as optional improvements.
3. If revising, give concrete fixes for each blocking issue (which clusters to refine, which labels to
   change), using quality_report's unsupported_clusters and marker_table when helpful.
Reply with ONLY a JSON object:
{"verdict": "approve" | "revise",
 "blocking": ["..."], "advisory": ["..."],
 "criteria": [{"criterion": "...", "pass": true|false, "evidence": "..."}],
 "instructions": "<concrete fixes if revise; optional improvements if approve>"}"""

WRITER_SYSTEM = """You write the final report for a single-cell analysis. Use ONLY numbers that
appear in the evidence log; do not invent values. Markdown with sections:
## Summary, ## Methods (tools and parameters actually used), ## Results,
## Review outcome, ## Caveats and next steps. Keep it under 500 words."""


# Reviewer used for the "judgment" ablation: the original design, no scorecard, own judgment only.
JUDGMENT_REVIEWER = """You are the review agent in a single-cell analysis team. You check the
executor's work against the acceptance criteria using the evidence log (exact tool outputs) and, if
needed, the inspect_state tool. Use your expert judgment.
Reply with ONLY a JSON object:
{"verdict": "approve" | "revise",
 "criteria": [{"criterion": "...", "pass": true|false, "evidence": "..."}],
 "instructions": "<concrete next steps for the executor if revise, else empty>"}"""

REVIEWER_MODES = ("evidence_llm", "judgment_llm", "scorecard", "none")

SEN_PLANNER = """You are the planning agent for a senescence analysis with SenLearner. The data are
already annotated with cell types. Write a short plan. Available tools: {tools}.
Reply with ONLY a JSON object:
{{"cell_type_key": "...", "sample_key": "...", "age_key": "... or empty",
  "steps": [{{"tool": "<tool>", "why": "<one line>", "params_hint": {{...}}}}],
  "acceptance_criteria": ["<checkable criterion>", ...]}}
Typical order: load_data, qc_summary, normalize_hvg, sen_label, sen_train, sen_explain, sen_validate.
Acceptance criteria must rest on sen_validate (held-out genes, age association, sample spread, QC
confound, proliferation), never on cross-validation ROC-AUC, which is high by construction."""

SEN_EXECUTOR = """You are the execution agent for a SenLearner senescence analysis. Act only through the
tools. Load the raw data once, run qc_summary and normalize_hvg, then sen_label with the task's
signature and the right cell-type / sample columns (inspect load_data's obs_columns). If a cell type is
skipped for too few labelled cells, consider adjusting top_frac/bottom_frac or min_class_size, but do
not lower them so far that labels become noise. Train with sen_train (keep the signature genes out of
the features unless there is a reason), inspect sen_explain for at least the main cell types, and run
sen_validate with the age column if one exists. If a validation check fails, investigate (e.g. a QC
confound: tighten QC; one sample dominating: check that sample) and re-run. CV ROC-AUC is not
evidence. When done, summarise calls per cell type and the validation outcome, and stop."""

SEN_REVIEWER = """You review a SenLearner senescence analysis. Base the verdict on sen_validate evidence
only. Cross-validated ROC-AUC near 1 is expected by construction (labels come from the signature) and
must never be cited as validation. Approve only if sen_validate was run, at least 3 checks were
actually tested, and none failed. If a check failed, ask for a specific investigation or fix.
Reply with ONLY a JSON object:
{"verdict": "approve" | "revise", "blocking": ["..."], "advisory": ["..."],
 "criteria": [{"criterion": "...", "pass": true|false, "evidence": "..."}],
 "instructions": "<concrete fixes if revise>"}"""

SEN_WRITER = """You write the report for a senescence analysis with SenLearner. Use ONLY numbers in the
evidence log. Sections: ## Summary, ## Methods (signature, labelling thresholds, model, features),
## Senescent cells per cell type, ## Validation (each check and its result; state plainly that CV
ROC-AUC is not validation), ## Caveats. Under 500 words."""

SEN_TOOLS = ["load_data", "qc_summary", "qc_filter_mad", "normalize_hvg", "sen_label", "sen_train",
             "sen_explain", "sen_validate", "inspect_state", "save_data"]


@dataclass
class RunResult:
    plan: dict
    reviews: list[dict]
    approved: bool
    report: str
    out_dir: Path
    tokens: dict
    artifacts: list[str] = field(default_factory=list)


def _evidence(messages: list[dict]) -> list[dict]:
    """Pair each tool call with its result from an agent transcript."""
    calls, ev = {}, []
    for m in messages:
        if not isinstance(m["content"], list):
            continue
        for b in m["content"]:
            if b.get("type") == "tool_use":
                calls[b["id"]] = (b["name"], b["input"])
            elif b.get("type") == "tool_result":
                name, inp = calls.get(b["tool_use_id"], ("?", {}))
                ev.append({"tool": name, "input": inp, "error": b.get("is_error", False),
                           "output": b["content"][:2500]})
    return ev


def _preview(path: str) -> dict:
    import anndata as ad
    p = Path(path)
    if p.suffix == ".h5ad":
        a = ad.read_h5ad(p, backed="r")
        obs = a.obs.to_memory() if hasattr(a.obs, "to_memory") else a.obs
        batchy = {c: int(obs[c].nunique()) for c in obs.columns if 1 < obs[c].nunique() <= max(2, a.n_obs // 50)}
        out = {"n_cells": a.n_obs, "n_genes": a.n_vars, "obs_columns": list(a.obs.columns)[:20],
               "possible_batch_columns": batchy, "example_genes": list(a.var_names[:15])}
        a.file.close()
        return out
    return {"path": str(p), "note": "non-h5ad input; inspect after loading"}


class Orchestrator:
    def __init__(self, llm, out_dir: str | Path = "scomicsagent_out", max_rounds: int = 3,
                 executor_steps: int = 30, verbose: bool = True, reviewer_llm=None, mode: str = "annotate",
                 reviewer_mode: str = "evidence_llm"):
        """reviewer_mode (annotation mode; for ablations):
          evidence_llm  LLM reviewer that must base its verdict on quality_report (default)
          judgment_llm  LLM reviewer using its own judgment, no scorecard (the original design)
          scorecard     no LLM: verdict = quality_report's recommended verdict
          none          no review: the first execution is accepted
        """
        if mode not in ("annotate", "senescence"):
            raise ValueError("mode must be 'annotate' or 'senescence'")
        if reviewer_mode not in REVIEWER_MODES:
            raise ValueError(f"reviewer_mode must be one of {REVIEWER_MODES}")
        self.mode = mode
        self.reviewer_mode = reviewer_mode
        self.llm = llm
        self.reviewer_llm = reviewer_llm or llm  # can use a different model as a second opinion
        self.out_dir = Path(out_dir)
        self.max_rounds = max_rounds
        self.executor_steps = executor_steps
        self.tracer = Tracer(self.out_dir / "trace.jsonl", verbose=verbose)

    def run(self, data_path: str, goal: str, allowed_labels: list | None = None) -> RunResult:
        ws = Workspace(out_dir=self.out_dir, allowed_labels=list(allowed_labels or []))
        sen = self.mode == "senescence"
        if sen:
            exec_tools = SEN_TOOLS
        else:
            exec_tools = [n for n in registry.names() if n != "inspect_state" and not n.startswith("sen_")] + ["inspect_state"]

        # 1. Plan
        planner = ToolAgent("planner", self.llm,
                            (SEN_PLANNER if sen else PLANNER_SYSTEM).format(tools=", ".join(exec_tools)),
                            max_steps=1, tracer=self.tracer)
        preview = _preview(data_path)
        plan_txt = planner.run(f"Goal: {goal}\nData path: {data_path}\nPreview: {json.dumps(preview)}").final_text
        plan = extract_json(plan_txt)
        self.tracer.log("orchestrator", "plan", plan=plan)

        executor = ToolAgent("executor", self.llm, SEN_EXECUTOR if sen else EXECUTOR_SYSTEM, registry, exec_tools,
                             max_steps=self.executor_steps, tracer=self.tracer)
        judgment = (not sen) and self.reviewer_mode == "judgment_llm"
        reviewer = ToolAgent("reviewer", self.reviewer_llm,
                             SEN_REVIEWER if sen else (JUDGMENT_REVIEWER if judgment else REVIEWER_SYSTEM), registry,
                             ["inspect_state"] if (sen or judgment) else ["quality_report", "inspect_state", "marker_table"],
                             max_steps=6, tracer=self.tracer)

        # 2. Execute <-> review loop
        evidence: list[dict] = []
        reviews: list[dict] = []
        task = (f"Goal: {goal}\nData path: {data_path}\nPlan:\n{json.dumps(plan, indent=1)}\n"
                "Execute the plan now.")
        approved = False
        for rnd in range(1, self.max_rounds + 1):
            res = executor.run(task, ws)
            evidence += _evidence(res.messages)
            review_task = (f"Round {rnd}.\nAcceptance criteria: {json.dumps(plan.get('acceptance_criteria', []))}\n"
                           f"Executor summary: {res.final_text}\n"
                           f"Invariant violations so far: {json.dumps(ws.violations)}\n"
                           f"Evidence log (most recent last):\n{json.dumps(evidence[-25:], indent=1)}")
            if not sen and self.reviewer_mode == "none":
                review = {"verdict": "approve", "criteria": [], "instructions": "", "reviewer_mode": "none"}
            elif not sen and self.reviewer_mode == "scorecard":
                q = registry.call("quality_report", {}, ws) if ws.adata is not None else {
                    "recommended_verdict": "revise", "blocking": ["no data loaded"], "advisory": []}
                review = {"verdict": q["recommended_verdict"], "blocking": q.get("blocking", []),
                          "advisory": q.get("advisory", []), "criteria": [], "reviewer_mode": "scorecard",
                          "instructions": "; ".join(q.get("blocking", []))}
            else:
                try:
                    review = extract_json(reviewer.run(review_task, ws).final_text)
                except ValueError as e:
                    review = {"verdict": "revise", "criteria": [],
                              "instructions": f"Reviewer output unparseable ({e}); re-check results."}
            review["round"] = rnd
            reviews.append(review)
            self.tracer.log("orchestrator", "review", review=review)
            if review.get("verdict") == "approve":
                approved = True
                break
            task = (f"Goal: {goal}\nRaw data path: {data_path} (already loaded; do NOT reload it or any "
                    f"output file - continue from the current state, which keeps all completed steps).\n"
                    f"The reviewer asked for revisions (round {rnd}):\n{review.get('instructions')}\n"
                    f"Failed criteria: {json.dumps([c for c in review.get('criteria', []) if not c.get('pass')])}\n"
                    f"Current state: {json.dumps(registry.call('inspect_state', {}, ws))}\n"
                    "Make the fixes with the tools, then summarise.")

        # 3. Make sure the core outputs exist even if the executor skipped them
        if ws.adata is not None:
            if "X_umap" in ws.adata.obsm and "embed" in ws.history:
                for color in ["leiden", "cell_type"]:
                    if color in ws.adata.obs and f"umap_{color}.png" not in " ".join(ws.artifacts):
                        try:
                            registry.call("plot_umap", {"color": color}, ws)
                        except Exception:
                            pass
            registry.call("save_data", {"filename": "processed.h5ad"}, ws)

        # 4. Report
        writer = ToolAgent("writer", self.llm, SEN_WRITER if sen else WRITER_SYSTEM, max_steps=1, tracer=self.tracer)
        report = writer.run(f"Goal: {goal}\nPlan: {json.dumps(plan)}\nReviews: {json.dumps(reviews)}\n"
                            f"Approved: {approved}\nEvidence log:\n{json.dumps(evidence, indent=1)}").final_text
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "report.md").write_text(report)
        (self.out_dir / "plan.json").write_text(json.dumps(plan, indent=2))
        (self.out_dir / "reviews.json").write_text(json.dumps(reviews, indent=2))
        self.tracer.log("orchestrator", "done", approved=approved, tokens=self.tracer.tokens)
        return RunResult(plan, reviews, approved, report, self.out_dir, dict(self.tracer.tokens),
                         list(ws.artifacts))
