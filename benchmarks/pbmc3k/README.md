# PBMC 3k benchmark

**Data:** 10x PBMC 3k, 2,638 cells after the standard QC, with the published 8-type annotation from the Scanpy/Seurat tutorial (CD4 T, CD8 T, NK, B, CD14+ monocytes, FCGR3A+ monocytes, dendritic cells, megakaryocytes).

```bash
python benchmarks/pbmc3k/prepare.py        # downloads from GitHub, rebuilds exact raw counts, writes the label CSV
python benchmarks/pbmc3k/run_baseline.py   # no-LLM baseline at fixed settings
```

`prepare.py` gets the cellxgene example dataset (`chanzuckerberg/cellxgene`, `example-dataset/pbmc3k.h5ad`). Its `.raw` slot holds log1p(raw counts), so `expm1` gives back the integer counts exactly (max deviation 6e-5). The script checks the counts are integers and that each cell's total matches.

## Baseline (no LLM)

The scOmicsAgent tools at default QC, normalization and embedding settings, with three Leiden resolutions and two marker panels. Annotation z-scores each marker gene's mean expression across clusters. A cluster whose best and runner-up types are closer than 0.3 z is labeled "Unresolved", which counts as wrong.

| Panel | Resolution | Clusters | ARI | NMI | Label accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| built-in (coarse) | 0.3 | 6 | 0.829 | 0.827 | 0.572 | 0.480 |
| built-in (coarse) | 0.6 | 6 | 0.830 | 0.826 | 0.569 | 0.480 |
| built-in (coarse) | 1.0 | 9 | 0.628 | 0.786 | 0.721 | 0.707 |
| PBMC panel | 0.3 | 6 | 0.829 | 0.827 | 0.630 | 0.547 |
| PBMC panel | 0.6 | 6 | 0.830 | 0.826 | 0.627 | 0.545 |
| PBMC panel | 1.0 | 9 | 0.628 | 0.786 | **0.938** | **0.926** |

Per-class recall at the best setting (PBMC panel, res 1.0): B 0.99, NK 0.96, CD4 T 0.97, DC 0.95, FCGR3A+ mono 0.94, megakaryocytes 0.93, CD14+ mono 0.90, CD8 T 0.83.

**What it shows.** At 6 clusters, CD4 and CD8 T cells share a cluster and so do the two monocyte types. Those clusters come out as unresolved, and accuracy stays near 60%. At 9 clusters the subtypes separate and accuracy reaches 94%. ARI drops at the same time, because the extra cluster splits CD4 T cells that the published annotation keeps together. **The agents are scored on whether the planner, executor and reviewer reach this setting on their own, without being told the resolution or the marker panel.**

## First agent run: what it caught (Dec 1, 2026)

The first run with Claude Sonnet surfaced three bugs in the tools, and the reviewer caught the first one:

1. `embed` scaled the expression matrix in place, so marker genes and annotation scores were computed on scaled data. Every fold change came out NaN and ribosomal genes ranked top. **The reviewer refused to approve because "cluster 0 is labelled CD4 T cell but its top markers are ribosomal genes."** Fixed: PCA now runs on a scaled copy, and X keeps log-normalized values.
2. In revision rounds the executor wasn't given the raw-data path. It reloaded the processed output, which wiped its progress. Fixed: revision tasks carry the path, `load_data` refuses to reload unless asked and rejects non-raw input, and `inspect_state` reports the source file.
3. If the executor's state was reset, the benchmark crashed looking for the output file. Fixed: output is always saved, and missing outputs are recorded instead of crashing.

Fixing (1) also showed that cell-level gene-set scores on log data under-call CD8 T cells, whose markers are weakly expressed. Annotation now z-scores each marker across clusters.

## Repeated runs (n = 5 per setup, Dec 1, 2026)

`python benchmarks/run_repeats.py --case pbmc3k --n 5 --setups sonnet,sonnet+opus`

| Setup | n | Approved | Label accuracy | Macro-F1 | ARI | Cost/run |
|---|---|---|---|---|---|---|
| Baseline (best fixed setting) | – | – | 0.938 | 0.926 | 0.628 | $0 |
| Sonnet 5.5 (all agents) | 5 | 40% | 0.928 ± 0.040 | 0.902 ± 0.069 | 0.684 ± 0.103 | $0.47 |
| **Sonnet 5.5 + Opus 5.5 reviewer** | 5 | 80% | **0.947 ± 0.005** | 0.909 ± 0.051 | 0.647 ± 0.024 | $0.50 |

Per run:

| Setup | Rep | Approved | Accuracy | Macro-F1 | ARI | Cost |
|---|---|---|---|---|---|---|
| Sonnet | 1 | no | 0.941 | 0.924 | 0.629 | $0.45 |
| Sonnet | 2 | yes | 0.857 | 0.779 | 0.867 | $0.25 |
| Sonnet | 3 | no | 0.942 | 0.926 | 0.631 | $0.76 |
| Sonnet | 4 | no | 0.948 | 0.938 | 0.642 | $0.50 |
| Sonnet | 5 | yes | 0.952 | 0.944 | 0.653 | $0.41 |
| Sonnet + Opus reviewer | 1 | yes | 0.950 | 0.939 | 0.647 | $0.36 |
| Sonnet + Opus reviewer | 2 | no | 0.950 | 0.820 | 0.644 | $1.09 |
| Sonnet + Opus reviewer | 3 | yes | 0.941 | 0.924 | 0.629 | $0.29 |
| Sonnet + Opus reviewer | 4 | yes | 0.952 | 0.940 | 0.687 | $0.36 |
| Sonnet + Opus reviewer | 5 | yes | 0.941 | 0.924 | 0.629 | $0.38 |

**Findings.**
1. **An Opus reviewer makes the system consistent.** Sonnet + Opus scored 0.941–0.952 accuracy in all five runs (SD 0.005), with a mean above the expert-tuned baseline. Sonnet alone averaged a little lower and varied eight times as much (SD 0.040), because of one run (rep 2) where it mislabeled a cluster after finding a grouping closer to the published one (ARI 0.87).
2. **The reviewer's verdict doesn't predict accuracy.** Sonnet reviewing Sonnet rejected three runs that scored 94–95% and approved the 86% run. Opus approved 4/5, and the one it rejected (rep 2, which also cost the most) had the highest accuracy but lost a rare type, so its macro-F1 dropped. The reviewer can check thresholds and invariants, but it has no tool to check a label against marker expression. That's the next thing to add.
3. **Free-form naming breaks scoring.** Three runs first scored ~0.72 because the agent wrote "CD14 Mono" / "FCGR3A Mono". The fix was in the scorer (word-level abbreviation and token matching, re-scored for free with `rescore_repeats`). New cases built with `make_case.py` give the agents the published label names, and free naming is kept as a separate `--no-vocab` test.
4. **Total cost:** $4.85 for 10 full runs.

## Agent runs

```python
from scomicsagent import EvalCase, Orchestrator, make_llm, run_benchmark
case = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad",
                "QC, cluster and annotate the major PBMC cell types at the resolution of a standard PBMC atlas.",
                labels_csv="data/pbmc3k_labels.csv")
for spec in ["claude", "qwen"]:
    print(run_benchmark([case], lambda d: Orchestrator(make_llm(spec), d), f"benchmarks/pbmc3k/results/{spec}"))
```

| Setup | Approved | Review rounds | Label accuracy | Macro-F1 | ARI | Retention | Tokens |
|---|---|---|---|---|---|---|---|
| Baseline (best fixed setting) | – | – | 0.938 | 0.926 | 0.628 | 1.000 | 0 |
| Sonnet 5.5 (all agents) | yes | 1 | 0.939 | 0.810 | 0.629 | 0.990 | 116,586 |
| **Sonnet 5.5 + Opus 5.5 reviewer** | yes | 1 | **0.950** | **0.934** | **0.655** | 0.993 | 75,015 |

*Single runs, Dec 1, 2026. The agents were given only the goal sentence above: no resolution, marker panel or QC thresholds.*

Per-class recall:

| | B | CD14+ mono | CD4 T | CD8 T | DC | FCGR3A+ mono | Megakaryocytes | NK |
|---|---|---|---|---|---|---|---|---|
| Baseline | 0.99 | 0.90 | 0.97 | 0.83 | 0.95 | 0.94 | 0.93 | 0.96 |
| Sonnet | 0.99 | 0.89 | 0.97 | 0.84 | 0.90 | 0.99 | **0.00** | 0.97 |
| Sonnet + Opus reviewer | 0.99 | 0.99 | 0.97 | 0.83 | 0.87 | 0.87 | 0.85 | 0.97 |

**Takeaways so far.**
- Both setups chose QC thresholds from the data (about 99% of cells kept) and settled on 9 clusters without being told a resolution. The baseline needed resolution 1.0 to separate the subtypes. The Opus-reviewed run reached a comparable split at 0.8.
- The Sonnet-only run lost the 15-cell megakaryocyte population, which pulls its macro-F1 down even though its overall accuracy matches the baseline. The Opus-reviewed run kept and correctly named it, and beat the baseline on accuracy, macro-F1 and ARI.
- These are single runs. LLM runs vary, so repeated runs with error bars come next.
