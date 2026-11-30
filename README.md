# scAgent

A multi-agent, tool-using LLM system that runs single-cell RNA-seq analysis from a plain-language goal.

You give it a dataset and a goal ("QC, cluster and annotate the immune cells"). Four agents split the work: one plans, one carries out the plan with Scanpy tools, one checks the results and sends the work back when they fall short, and one writes the report. Every decision and tool call is logged.

```
python -m scagent run pbmc3k.h5ad --goal "QC, cluster and annotate cell types"
```

## How it works

```mermaid
flowchart LR
    U[Goal + dataset] --> P[Planner<br/>no tools]
    P -->|JSON plan +<br/>acceptance criteria| E[Executor<br/>11 analysis tools]
    E -->|summary +<br/>tool outputs| R[Reviewer<br/>read-only tools]
    R -->|revise:<br/>specific fixes| E
    R -->|approve| W[Writer<br/>no tools]
    W --> O[report.md, UMAPs,<br/>processed.h5ad, trace.jsonl]
```

| Agent | Tools | Job |
|---|---|---|
| Planner | none | Reads a preview of the data, works out the species and mito prefix, writes a step plan and **checkable acceptance criteria** (e.g. "keeps ≥70% of cells", "no cluster under 0.5% of cells"). |
| Executor | `load_data`, `qc_summary`, `filter_cells`, `normalize_hvg`, `embed`, `cluster`, `find_markers`, `annotate`, `plot_umap`, `save_data`, `inspect_state` | Runs the plan. Picks QC thresholds from the observed quantiles instead of using defaults, and re-clusters when the clusters look wrong. |
| Reviewer | `inspect_state` only | Checks each criterion against the exact tool outputs. Returns `approve`, or `revise` with concrete instructions. Can run on a different model for a second opinion. |
| Writer | none | Writes the methods and results using only numbers that appear in the evidence log. |

The Executor and Reviewer loop until the Reviewer approves or `max_rounds` is reached.

## Design decisions

- **Typed tools, no free-form code.** The agents can only act through 11 allow-listed functions. Each tool's JSON schema is built from its Python signature, and arguments are checked before anything runs. This keeps runs reproducible and safe to point at shared data on a cluster.
- **Tools return summaries, not data.** A tool returns quantiles, cluster sizes, silhouette scores and marker lists, never the matrix. Context stays small, and the model reasons over the same numbers a person would look at.
- **Errors go back to the model.** Bad arguments, a missing file, or a step run out of order (e.g. clustering before embedding) come back to the agent as `is_error` tool results with a clear message, so it can fix the call and keep going.
- **Separate roles with different permissions.** The Reviewer can't change the data, and the Planner and Writer can't call tools. Each agent's tool list is enforced in the loop, not just stated in the prompt.
- **Grounded reporting.** The Reviewer and Writer both see the paired tool-call/tool-result log, so the claims in the report can be traced back to a tool output.
- **Full tracing.** `trace.jsonl` records every LLM turn, tool call, result, review verdict and token count, so you can audit a run or replay it.
- **Testable without an API key.** `ScriptedLLM` stands in for the model. The test suite runs the whole multi-agent workflow offline, including a case where the Reviewer rejects over-split clusters and the Executor fixes them.

## Quick start

```bash
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...
python -m scagent run data.h5ad --goal "QC, cluster and annotate cell types" --out results/
# optional: use a different model for the reviewer
python -m scagent run data.h5ad --reviewer-model claude-opus-5-5
```

Outputs in `results/`: `report.md`, `plan.json`, `reviews.json`, `trace.jsonl`, `umap_leiden.png`, `umap_cell_type.png`, `processed.h5ad`.

From Python or Jupyter:

```python
from scagent import AnthropicLLM, Orchestrator
res = Orchestrator(AnthropicLLM(), out_dir="results").run("data.h5ad", "QC, cluster and annotate")
print(res.approved, res.tokens)
```

See `examples/quickstart.ipynb` for a run on PBMC 3k.

## Try it offline

```bash
python examples/demo_offline.py   # full workflow, a rule-based policy stands in for the LLM
pytest -q                         # 7 tests: tools, agent loop, error recovery, allow-list, multi-agent review loop
```

Sample trace from the offline demo:

```
[executor] -> cluster({"resolution": 3.0})
[executor] <- cluster ok: {"n_clusters": 17, ...}
[reviewer] {"verdict": "revise", ... "instructions": "Over-split: re-cluster at resolution ~0.3 and annotate."}
[executor] -> cluster({"resolution": 0.3})
[executor] <- cluster ok: {"n_clusters": 4, "silhouette": 0.272, ...}
[executor] -> annotate({})
[reviewer] {"verdict": "approve", ...}
```

## Invariants

Each tool declares its modality, the steps that must come before it, and checks that must hold after it runs:

```python
@registry.register("Leiden clustering ...", modality="any", requires=["embed"],
                   invariants=[inv_clusters(min_frac=0.005, max_clusters=60)])
```

If a check fails (QC dropped more than half the cells, a cluster under 0.5% of cells, a negative silhouette, too many unresolved annotations), the problem is attached to the tool result and passed to the Reviewer, which counts it as a failed criterion. Adding a new modality means registering its tools and writing its own checks. The agent loop and the review logic stay the same.

## Evaluation against published labels

```python
from scagent import EvalCase, Orchestrator, AnthropicLLM, run_benchmark

cases = [EvalCase("pbmc3k", "data/pbmc3k.h5ad", "QC, cluster and annotate",
                  labels_csv="data/pbmc3k_labels.csv")]          # barcode,label
df = run_benchmark(cases, lambda d: Orchestrator(AnthropicLLM(), d), "bench/")
```

Each case is scored on cell retention, ARI/NMI of the clusters against the published labels, label accuracy, macro-F1 and per-class recall, along with the review verdicts and token cost. The scoring only compares cell labels, so it works the same for any modality.

## Adding a tool

```python
from scagent import registry, Workspace

@registry.register("Run doublet detection with Scrublet.",
                   {"expected_rate": "Expected doublet rate"})
def doublets(ws: Workspace, expected_rate: float = 0.06) -> dict:
    import scanpy as sc
    ws.require("load_data")
    sc.pp.scrublet(ws.adata, expected_doublet_rate=expected_rate)
    return {"predicted_doublets": int(ws.adata.obs.predicted_doublet.sum())}
```

The schema, argument checks and tracing come for free, and the Executor sees the new tool on its next run.

## Layout

```
scagent/
  llm.py           Anthropic backend (native tool use, retries) + ScriptedLLM for tests
  tools.py         Tool registry, schema generation, 11 Scanpy tools, Workspace state
  agent.py         ToolAgent loop, error handling, allow-list, Tracer
  orchestrator.py  Planner / Executor / Reviewer / Writer workflow
tests/             Synthetic data with known cell types; offline tests of the whole system
examples/          Offline demo and a Jupyter quickstart
```

## Roadmap

- Batch integration tool (per-sample normalization, then Harmony or scVI) for multi-sample data
- Multiome tools (ArchR/SnapATAC2 peak calling, gene activity) so the agents can handle snATAC
- An evaluation harness that scores annotation accuracy across public datasets with known labels
- Run tools as SLURM jobs for HPC-sized data

## License

MIT
