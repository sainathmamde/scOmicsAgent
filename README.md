# scOmicsAgent

A multi-agent, tool-using LLM system that runs single-cell RNA-seq analysis from a plain-language goal. Works with Claude or open-weight models such as Qwen.

You give it a dataset and a goal ("QC, cluster and annotate the immune cells"). Four agents split the work: one plans, one carries out the plan with Scanpy tools, one checks the results and sends the work back when they fall short, and one writes the report. Every decision and tool call is logged.

```
python -m scomicsagent run pbmc3k.h5ad --goal "QC, cluster and annotate cell types"
```

**Results so far**
- **PBMC 3k** (published 8-type annotation, 5 runs each): Sonnet 5.5 agents with an Opus 5.5 reviewer reached **94.7% ± 0.5%** label accuracy, against 93.8% for the best expert-tuned fixed pipeline, at about $0.50 per run. Sonnet alone averaged 92.8% ± 4.0%. [Details](benchmarks/pbmc3k)
- **Held-out human liver** (CELLxGENE, published after the models' training cutoff; 30,000 cells, 13 types): Opus 5.5 agents reached the baseline's accuracy in 3 of 4 runs and beat it on both accuracy and macro-F1 in one (0.816 / 0.857 vs 0.804 / 0.852). Sonnet stayed 4–10 points below. The write-up covers four rounds of fixes driven by audits of the agents' traces. [Details](benchmarks/liver2026)
- **Reviewer ablation (Sonnet 5.5, 4–5 runs per setup, agent version `benchmark-v1`):** on held-out liver, an LLM reviewer made labels worse, not better. With no review the agent averaged 0.790 accuracy / 0.815 macro-F1 at $0.24 per run; the scorecard alone gave 0.791 / 0.802 at $0.21; the evidence-based LLM reviewer 0.777 / 0.775 at $0.60; and an LLM reviewer using its own judgment 0.763 / 0.717 at $0.91, never approving a run. On PBMC 3k all setups reach 0.934–0.937 accuracy. [Details](#reviewer-ablation-and-trap-suite)
- **Trap suite (PBMC 3k, 3 seeds):** a scAI-style plausibility gate passed all 9 planted artifacts (donor-specific, damaged cells, a known normal type) as plausible discoveries; the evidence checks in `rare_cluster_check` identified all 9 and kept the genuine novel state as a candidate in 3 of 3.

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
| Executor | `load_data`, `qc_summary`, `qc_filter_mad`, `filter_cells`, `detect_doublets`, `normalize_hvg`, `embed`, `integrate`, `cluster_scan`, `cluster`, `refine_clusters`, `find_markers`, `annotate`, `marker_table`, `plot_umap`, `save_data`, `inspect_state` | Runs the plan. Picks QC thresholds from the observed quantiles instead of using defaults, and re-clusters when the clusters look wrong. |
| Reviewer | `quality_report`, `marker_table`, `inspect_state` (read-only) | Checks each criterion against the exact tool outputs. Returns `approve`, or `revise` with concrete instructions. Can run on a different model for a second opinion. |
| Writer | none | Writes the methods and results using only numbers that appear in the evidence log. |

The Executor and Reviewer loop until the Reviewer approves or `max_rounds` is reached.

## Design decisions

- **Typed tools, no free-form code.** The agents can only act through 17 allow-listed functions. Each tool's JSON schema is built from its Python signature, and arguments are checked before anything runs. This keeps runs reproducible and safe to point at shared data on a cluster.
- **Tools return summaries, not data.** A tool returns quantiles, cluster sizes, silhouette scores and marker lists, never the matrix. Context stays small, and the model reasons over the same numbers a person would look at.
- **Errors go back to the model.** Bad arguments, a missing file, or a step run out of order (e.g. clustering before embedding) come back to the agent as `is_error` tool results with a clear message, so it can fix the call and keep going.
- **Separate roles with different permissions.** The Reviewer can't change the data, and the Planner and Writer can't call tools. Each agent's tool list is enforced in the loop, not just stated in the prompt.
- **Grounded reporting.** The Reviewer and Writer both see the paired tool-call/tool-result log, so the claims in the report can be traced back to a tool output.
- **Full tracing.** `trace.jsonl` records every LLM turn, tool call, result, review verdict and token count, so you can audit a run or replay it.
- **Testable without an API key.** `ScriptedLLM` stands in for the model. The test suite runs the whole multi-agent workflow offline, including a case where the Reviewer rejects over-split clusters and the Executor fixes them.

## Quick start

Requires Python 3.12 or newer (3.13 recommended; older scanpy releases break on large datasets with current scipy/umap).

```bash
conda create -n scomicsagent python=3.13 && conda activate scomicsagent
pip install -e ".[dev]"
export ANTHROPIC_API_KEY=...          # or serve an open model, see Models below
python -m scomicsagent run data.h5ad --goal "QC, cluster and annotate cell types" --out results/
```

Outputs in `results/`: `report.md`, `plan.json`, `reviews.json`, `trace.jsonl`, `umap_leiden.png`, `umap_cell_type.png`, `processed.h5ad`.

From Python or Jupyter:

```python
from scomicsagent import Orchestrator, make_llm
res = Orchestrator(make_llm("claude"), out_dir="results").run("data.h5ad", "QC, cluster and annotate")
print(res.approved, res.tokens)
```

See `examples/quickstart.ipynb` for a run on PBMC 3k.

## Try it offline

```bash
python examples/demo_offline.py   # full workflow, a rule-based policy stands in for the LLM
pytest -q                         # tools, best-practice QC, batch correction, reward, failure taxonomy, MCP, eval, agent loop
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

## How the reviewer decides

The reviewer's verdict is evidence-based. `quality_report` scores the result:

- **Blocking** (labels are likely wrong): too few cells with labels backed by their markers, too many Unresolved cells, labels outside the allowed list, stale or missing labels, or QC that kept under half the cells.
- **Advisory** (worth improving, but no reason to reject): other invariant warnings and choices the reviewer would have made differently.

The reviewer approves when nothing is blocking, unless it finds a specific error the scorecard missed. A label counts as marker-backed when its markers are detected and enriched in the cluster, and fit at least as well as any other type's.

The thresholds are calibrated against runs with known accuracy: `benchmarks/calibrate_reviewer.py` recomputes the scorecard offline for every saved run, compares the verdicts with real accuracy, and sweeps the thresholds (no LLM calls needed).

**Calibration on 27 runs (PBMC 3k + held-out liver, Dec 1, 2026).** "Good" means accuracy within 2 points of that dataset's baseline.

| Approval rule | Balanced accuracy | Good runs approved | Bad runs rejected |
|---|---|---|---|
| Previous: LLM judgment | 0.657 | 5 / 13 | 13 / 14 |
| Scorecard, marker support ≥ 0.80 | 0.714 | 13 / 13 | 6 / 14 |
| **Scorecard, marker support ≥ 0.90 (default)** | **0.857** | **13 / 13** | **10 / 14** |

Marker-supported cell share tracks accuracy closely (Spearman ρ = +0.88). The Unresolved share (ρ = −0.63) and cluster count (ρ = −0.52) track it less well. Caveats: the threshold was chosen on these same runs, so new runs are the real test. And marker support can't detect clusters that mix types in a way that differs from the published annotation (one PBMC run had 100% marker support at 86% accuracy).

## Reviewer ablation and trap suite

**Does the LLM reviewer help?** `paper_run.py` runs the same agent with four reviewer setups: the evidence-based LLM reviewer (default), an LLM reviewer using its own judgment, the scorecard alone with no LLM, and no review. Sonnet 5.5, mean ± SD over 4–5 runs; total cost of all 38 runs about $14:

| Dataset | Reviewer | n | Accuracy | Macro-F1 | Approved | $/run |
|---|---|---|---|---|---|---|
| Liver (held out) | none | 4 | 0.790 ± 0.017 | **0.815 ± 0.011** | 100% | $0.24 |
| Liver (held out) | scorecard only | 4 | **0.791 ± 0.015** | 0.802 ± 0.026 | 100% | $0.21 |
| Liver (held out) | evidence LLM | 5 | 0.777 ± 0.028 | 0.775 ± 0.053 | 100% | $0.60 |
| Liver (held out) | judgment LLM | 5 | 0.763 ± 0.020 | 0.717 ± 0.065 | 0% | $0.91 |
| Liver (held out) | fixed pipeline, resolution chosen with the labels (oracle) | 1 | 0.804 | 0.852 | – | free |
| PBMC 3k | none | 5 | 0.934 ± 0.003 | 0.798 ± 0.005 | 100% | $0.13 |
| PBMC 3k | scorecard only | 5 | 0.935 ± 0.003 | 0.836 ± 0.048 | 100% | $0.16 |
| PBMC 3k | evidence LLM | 5 | 0.937 ± 0.001 | 0.800 ± 0.001 | 100% | $0.18 |
| PBMC 3k | judgment LLM | 5 | 0.936 ± 0.003 | 0.840 ± 0.056 | 40% | $0.52 |
| PBMC 3k | CellTypist Immune_All_Low (labels mapped to PBMC 3k names) | 1 | 0.936 | 0.797 | – | free |
| PBMC 3k | fixed pipeline (oracle) | 1 | 0.939 | 0.914 | – | free |

On data the models have not seen, LLM review lowered macro-F1 by 4 points (evidence-based) to 10 points (own judgment) relative to no review, at 2.5–4× the cost; the judgment reviewer never approved a liver run and rejected 3 of 5 equally accurate PBMC runs. Checks that need no LLM (the scorecard) matched no review on accuracy while still giving a pass/fail signal, which the [reviewer calibration](#how-the-reviewer-decides) showed separates good runs from bad. On PBMC 3k, the agent matches CellTypist once CellTypist's finer labels are mapped to the published ones. Runs are small (n = 4–5 per setup) and from one held-out dataset, so the effect sizes are estimates.

**Plausible is not the same as correct.** `benchmarks/trap_suite.py` plants five populations (~1% of cells each) into a real dataset and checks how each is judged:

| Planted population | Formed own cluster | Plausibility gate passes | Evidence check correct |
|---|---|---|---|
| Donor-specific artifact | 3/3 | 3/3 | 3/3 |
| Damaged cells | 3/3 | 3/3 | 3/3 |
| Known normal type (ciliated cells) | 3/3 | 3/3 | 3/3 |
| Genuine novel state (control) | 3/3 | 3/3 | 3/3 (kept as candidate) |
| Doublets | 0/3 | – | – (cell-level recall 0.38 at the 10x rate) |

The plausibility gate is our reimplementation of the rarity and distinctness components of the scAI Scientist gate (Ravideshik & Kellis, bioRxiv 2026, doi:10.64898/2026.12.03.770868), not the authors' code. Every isolated trap gets about the same score (V ≈ 0.765): distinctness saturates for any cluster that separates, so the score tracks cluster size. The evidence checks test what an artifact would look like instead: high mito with few genes, doublet scores, one donor, or a match to a known cell type.

## Annotation from several lines of evidence

The executor can check its labels against independent sources before committing them. None of these tools overwrites `cell_type`; each writes its own column.

| Tool | Evidence | Needs |
|---|---|---|
| `annotate` | the agent's own marker panel, z-scored per gene across clusters | a panel for this tissue |
| `reference_marker_scores` | each cluster's top 200 markers tested for overlap with every PanglaoDB cell type (hypergeometric) | nothing (PanglaoDB is fetched on first use) |
| `transfer_labels` | kNN vote on a labeled reference dataset's PCA | a labeled .h5ad from an independent study |
| `celltypist_annotate` | CellTypist pretrained models | `pip install "scomicsagent[celltypist]"`, model download |
| `compare_annotations` | per-cluster agree / compatible / disagree across all the above | two or more sources |
| `label_clusters` | commits final labels per cluster, with markers so `quality_report` and the reward can check them | |

Unprompted on PBMC3k (no tissue hint), `reference_marker_scores` ranks the right PanglaoDB type first for 7 of 9 clusters. `transfer_labels` from one half of PBMC3k to the other half gets 94% of cells right. `transfer_labels` refuses the dataset being analyzed as its own reference.

## Doublets, and cleaning your own data

`detect_doublets` runs per sample with one of three methods:

- `doubletfinder`: our Python reimplementation of DoubletFinder (McGinnis, Murrow & Gartner, Cell Systems 2019), from the published method, not the authors' R code. It simulates artificial doublets, measures each cell's share of artificial neighbors (pANN), and picks the neighborhood size per sample by BCmvn.
- `scrublet`: Scrublet via Scanpy.
- `consensus` (default): averages the two methods' ranks.

Every method calls the top expected-rate share of each sample (10x rule, ~0.8% per 1,000 cells, minus homotypic doublets once clusters exist), because Scrublet's automatic threshold called only 3–4 of 2,743 PBMC cells in our tests. `remove_doublets` drops them and forces normalization and clustering to rerun.

**Benchmark** (`benchmarks/doublet_bench.py`): 105 doublets planted into PBMC 3k by summing two cells of different published types, 3 seeds:

| Method | AUC | Recall, calling as many as planted |
|---|---|---|
| Scrublet | 0.929 ± 0.014 | 0.473 ± 0.080 |
| DoubletFinder (reimplementation) | 0.968 ± 0.002 | 0.502 ± 0.114 |
| **Consensus** | **0.971 ± 0.010** | **0.724 ± 0.033** |

The two methods catch different doublets, so the consensus recovers far more. PBMC 3k already contains real doublets that are not labeled, so these numbers understate precision.

**For your own data (no LLM, no API key):**

```bash
python -m scomicsagent clean-doublets my_data.h5ad --batch-key sample
```

It writes `my_data_doublets_removed.h5ad` (raw counts, doublets removed), `my_data_doublets_flagged.h5ad` (every cell, with scores and a `qc_pass` column), a per-sample `doublet_report.md`, and UMAPs of the scores. Low-quality cells are excluded from detection, as DoubletFinder recommends, but kept in the output unless you add `--drop-low-quality`. Use `--no-qc` if the data are already filtered and `--doublet-rate` if you know your loading rate.

## Follows sc-best-practices

The tools follow the [single-cell best-practices book](https://www.sc-best-practices.org/) (Heumos et al.):

| Step | Tool | Default |
|---|---|---|
| QC | `qc_filter_mad` | 5-MAD outliers on log counts, log genes and top-20-gene fraction; mito removed only above both 3 MADs and 8%; per sample |
| Doublets | `detect_doublets` | Scrublet on raw counts, per sample; flagged, not removed, by default |
| Normalization | `normalize_hvg` | shifted log to the median count depth |
| Gene selection | `normalize_hvg` | binomial deviance on raw counts, top 4,000, batch-aware (Pearson residuals and Seurat HVGs also available) |
| Clustering | `cluster_scan`, `cluster`, `refine_clusters` | Leiden (igraph), several resolutions compared, sub-clustering |
| Annotation | `annotate`, `marker_table` | tissue panel required; the reviewer checks every label against marker detection and enrichment |
| Integration | `integrate` | Harmony, MNN, ComBat, Scanorama or BBKNN, with a batch-mixing check |

Ambient-RNA correction (SoupX) isn't included, because public processed files usually lack the empty droplets it needs.

## Batch correction

`integrate(batch_key, method)` offers five methods, so the agents can pick one and switch if it doesn't work:

| Method | What it corrects | Good for |
|---|---|---|
| `harmony` (default) | PCA embedding | most multi-donor data |
| `mnn` | PCA embedding, via mutual nearest neighbours (fastMNN-style, built in) | batches that barely overlap |
| `combat` | gene expression (HVGs), then PCA again | mild, uniform shifts |
| `scanorama` | PCA embedding, MNN-based stitching | many batches |
| `bbknn` | the neighbour graph only | fast, no corrected embedding |

Every method reports **batch mixing** before and after, measured the same way: the entropy of donor labels among each cell's neighbours on the clustering graph (0 = separated, 1 = fully mixed). An invariant flags any method that leaves batches separated, and the reviewer sees it. Two caveats are built in. BBKNN mixes neighbours by construction, so its mixing score is marked as not meaningful. If Harmony finds every one of its clusters is single-batch (so its correction is exactly zero), it retries with softer assignments and says so.

On synthetic data with two fully separated donors (ARI 0.60 uncorrected), MNN recovered the cell types perfectly (ARI 1.00), Scanorama reached 0.75 and Harmony 0.71. ComBat and BBKNN didn't improve clustering, and the invariant flagged ComBat.

## Regression testing

Unit tests check that the code runs. `benchmarks/regression.py` checks that the system still works:

| Level | Cost | Fails when |
|---|---|---|
| `offline` | free | the no-LLM pipeline's accuracy, macro-F1, ARI or retention on a benchmark moves more than 0.01 from the recorded value |
| `agent` | about $0.50 | the agents' mean accuracy on PBMC 3k falls more than 2 points below the recorded floor |
| `failures` | free | a failure class that was fixed (default panel, reloads, off-vocabulary labels, unlabeled output, cluster thrashing) reappears in new runs |

Recorded values are in `benchmarks/regression_expected.json`. After an intentional change, re-record with `--update` and explain it in the commit.

The offline level has already caught a sensitivity worth knowing about. Switching the default QC to MAD-based filtering removed 12 more PBMC cells. That shifted the PCA enough that, at a fixed resolution of 0.6, the two monocyte subtypes merged and macro-F1 fell from 0.914 to 0.696. Subtype separation at any single resolution is fragile, which is why the agents scan resolutions and check markers.

## Use the tools from any MCP client

All the analysis tools (plus `quality_report`, `reward` and `reset_workspace`) are exposed as an MCP server, so Claude Desktop, Claude Code or any other MCP client can run an analysis step by step with the same schemas, checks and invariants the agents use:

```json
{"mcpServers": {"scomicsagent": {"command": "scomicsagent-mcp"}}}
```

or run `python -m scomicsagent.mcp_server` (stdio). The tools share one workspace per server process. `tests/test_mcp.py` runs a full analysis through a real MCP client.

## Models

scOmicsAgent works with Claude and with any model behind an OpenAI-compatible API, including open-weight models you serve yourself. Pick one with `--model provider:model` or a preset:

| `--model` | What it uses | Needs |
|---|---|---|
| `claude` (default) | `anthropic:claude-sonnet-5-5` | `ANTHROPIC_API_KEY` |
| `claude-opus` | `anthropic:claude-opus-5-5` | `ANTHROPIC_API_KEY` |
| `qwen` | `vllm:Qwen/Qwen3.8-27B` on `localhost:8000` | a vLLM server (free, your own GPU) |
| `vllm:<hf id>` / `sglang:<id>` / `ollama:<tag>` | any locally served model | the server; set `--base-url` if not local |
| `openrouter:<id>` / `together:<id>` | hosted open models | that provider's API key |
| `openai:<id>` | OpenAI | `OPENAI_API_KEY` |

```bash
python -m scomicsagent ping --model qwen --base-url http://gpu-node:8000/v1      # can it call tools?
python -m scomicsagent run data.h5ad --model qwen --base-url http://gpu-node:8000/v1
python -m scomicsagent run data.h5ad --model qwen --reviewer-model claude-opus  # open executor, Claude reviewer
```

The planner, executor and writer share `--model`, and the reviewer can use a different one. Open models sometimes leave tool calls in plain text instead of the structured field. The backend recovers both the Hermes JSON form and the Qwen XML form, and malformed arguments come back to the model as a tool error it can fix.

**Serving Qwen3.8-27B on an HPC cluster:** `examples/serve_qwen_tscc.sh` defines `install_vllm`, `serve_qwen`, `qwen_url`, `ping_qwen` and `stop_qwen` for SLURM. It needs one ~80 GB GPU. For vLLM, tool calling needs `--enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3`. Without those flags the model describes tool calls instead of making them.

Because the eval harness scores any backend against the same published labels, comparing models is one loop:

```python
from scomicsagent import EvalCase, Orchestrator, make_llm, run_benchmark
for spec in ["claude", "qwen"]:
    run_benchmark(cases, lambda d: Orchestrator(make_llm(spec), d), f"bench/{spec.replace(':','_')}")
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
from scomicsagent import EvalCase, Orchestrator, AnthropicLLM, run_benchmark

cases = [EvalCase("pbmc3k", "data/pbmc3k.h5ad", "QC, cluster and annotate",
                  labels_csv="data/pbmc3k_labels.csv")]          # barcode,label
df = run_benchmark(cases, lambda d: Orchestrator(AnthropicLLM(), d), "bench/")
```

Each case is scored on cell retention, ARI/NMI of the clusters against the published labels, label accuracy, macro-F1 and per-class recall, along with the review verdicts and token cost. The scoring only compares cell labels, so it works the same for any modality.

### The full benchmark in one command

```bash
python benchmarks/celltypist_baseline.py --case pbmc3k --model Immune_All_Low.pkl   # free external baseline
python benchmarks/paper_run.py --dry-run                                            # plan + cost estimate
python benchmarks/paper_run.py --n 3 --budget 80
```

`paper_run.py` runs every case × setup × repeat: model choice (`sonnet`, `opus`, `sonnet+opus`), the reviewer ablation (`opus~judgment`, `opus~scorecard`, `opus~none`) and best-of-3 by label-free reward (`opus@best3`). It estimates cost before starting, stops starting new runs at `--budget`, and resumes a stopped run without paying twice. The table in `benchmarks/results/paper/table.md` reports mean ± SD and adds the free baselines. The fixed-pipeline baseline picks its resolution using the labels, so it is marked as an oracle upper bound.

## Adding a tool

```python
from scomicsagent import registry, Workspace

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
scomicsagent/
  llm.py           Anthropic and OpenAI-compatible backends, tool-call recovery, make_llm, ScriptedLLM
  evaluate.py      EvalCase, scoring against published labels, run_benchmark
  tools.py         Tool registry, schema generation, 17 Scanpy tools, Workspace state
  agent.py         ToolAgent loop, error handling, allow-list, Tracer
  orchestrator.py  Planner / Executor / Reviewer / Writer workflow
  reward.py        Ground-truth-free reward (marker support, cluster stability, resolved share, batch mixing)
  failures.py      Failure taxonomy: detects known failure classes from run traces
  doublets.py      DoubletFinder reimplementation and doublet helpers
  annotation.py    extra annotation tools: database enrichment, label transfer, CellTypist, consensus
  mcp_server.py    MCP server exposing the tools
  senescence.py    Optional SenLearner workflow (see the end of this page)
benchmarks/        Cases, baselines, repeats, calibration, failure taxonomy, reward study, regression suite
tests/             Synthetic data with known answers; offline tests of the whole system
examples/          Offline demo and a Jupyter quickstart
```

## Additional workflow: senescence detection with SenLearner

This is a separate, optional workflow. Everything above is about cell-type annotation. `Orchestrator(..., mode="senescence")` runs on data that's already annotated. The agents find senescent cells in each cell type with [SenLearner](https://github.com/sainathmamde/SenLearner) and accept the calls only on independent evidence.

| Tool | Wraps | What it adds |
|---|---|---|
| `sen_label` | SenLearner `score_signature` + `label_cells` | species-aware signature and CDK-inhibitor matching; labelled-cell counts per cell type |
| `sen_train` | `SenLearner.fit_predict` | trains per cell type, keeping signature and CDK-inhibitor genes out of the features by default |
| `sen_explain` | `coefficients` | top genes, and how many are just signature genes |
| `sen_validate` | new | evidence the training labels can't contain: more calls in old than young, held-out SASP/arrest genes higher in called cells, calls spread across samples, no QC confound, no proliferation |

**Why validation is separate:** SenLearner's training labels come from a signature score, so cross-validated ROC-AUC near 1 shows the model can relearn its own labels, not that the cells are senescent. The reviewer is instructed never to cite it. In the tests, a trap dataset whose "senescent" cells are really low-quality cells still gets CV AUC above 0.9, and `sen_validate` rejects it (held-out genes, age association and QC confound fail). Real synthetic senescence passes all five checks.

```bash
pip install -e ".[senescence]"
python benchmarks/run_senescence.py --data data/liver_counts.h5ad --signature data/signature.txt \
    --cell-type-key cell_type --sample-key sample --age-key age --truth data/published_calls.csv --setups opus --n 3
```

It compares the agents with SenLearner's published defaults on the same data and validation, and scores both against published calls when given (precision, recall, F1, AUROC).

## Roadmap

- Batch integration tool (per-sample normalization, then Harmony or scVI) for multi-sample data
- Multiome tools (ArchR/SnapATAC2 peak calling, gene activity) so the agents can handle snATAC
- An evaluation harness that scores annotation accuracy across public datasets with known labels
- Run tools as SLURM jobs for HPC-sized data

## License

MIT
