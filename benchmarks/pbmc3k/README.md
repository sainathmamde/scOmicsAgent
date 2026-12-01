# PBMC 3k benchmark

**Data:** 10x PBMC 3k, 2,638 cells after the standard QC, with the published 8-type annotation from the Scanpy/Seurat tutorial (CD4 T, CD8 T, NK, B, CD14+ monocytes, FCGR3A+ monocytes, dendritic cells, megakaryocytes).

```bash
python benchmarks/pbmc3k/prepare.py        # downloads from GitHub, rebuilds exact raw counts, writes the label CSV
python benchmarks/pbmc3k/run_baseline.py   # no-LLM baseline at fixed settings
```

`prepare.py` gets the cellxgene example dataset (`chanzuckerberg/cellxgene`, `example-dataset/pbmc3k.h5ad`). Its `.raw` slot holds log1p(raw counts), so `expm1` gives back the integer counts exactly (max deviation 6e-5). The script checks the counts are integers and that each cell's total matches.

## Baseline (no LLM)

The scAgent tools at default QC, normalization and embedding settings, with three Leiden resolutions and two marker panels:

| Panel | Resolution | Clusters | ARI | NMI | Label accuracy | Macro-F1 |
|---|---|---|---|---|---|---|
| built-in (coarse) | 0.3 | 6 | 0.829 | 0.827 | 0.812 | 0.654 |
| built-in (coarse) | 0.6 | 6 | 0.830 | 0.826 | 0.809 | 0.652 |
| built-in (coarse) | 1.0 | 9 | 0.642 | 0.796 | 0.902 | 0.813 |
| PBMC panel | 0.3 | 6 | 0.829 | 0.827 | 0.812 | 0.654 |
| PBMC panel | 0.6 | 6 | 0.830 | 0.826 | 0.809 | 0.652 |
| PBMC panel | 1.0 | 9 | 0.642 | 0.796 | **0.948** | **0.938** |

Per-class recall at the best setting (PBMC panel, res 1.0): B 0.99, CD14+ mono 0.97, CD4 T 0.97, NK 0.96, DC 0.95, megakaryocytes 0.93, FCGR3A+ mono 0.89, CD8 T 0.83.

**What it shows.** At 6 clusters, CD4 and CD8 T cells share a cluster and so do the two monocyte types. Labeling whole clusters then tops out at about 81% accuracy, whatever marker panel you use. At 9 clusters the subtypes separate and accuracy reaches 95%. ARI drops at the same time, because the extra cluster splits CD4 T cells that the published annotation keeps together. A good analyst picks the resolution that separates known subtypes and still names every cluster. **That's the decision the agents are scored on: can the planner, executor and reviewer reach this setting on their own, without being told the resolution or the marker panel?**

## Agent runs

```python
from scagent import EvalCase, Orchestrator, make_llm, run_benchmark
case = EvalCase("pbmc3k", "data/pbmc3k_counts.h5ad",
                "QC, cluster and annotate the major PBMC cell types at the resolution of a standard PBMC atlas.",
                labels_csv="data/pbmc3k_labels.csv")
for spec in ["claude", "qwen"]:
    print(run_benchmark([case], lambda d: Orchestrator(make_llm(spec), d), f"benchmarks/pbmc3k/results/{spec}"))
```

| Model | Approved | Review rounds | Label accuracy | Macro-F1 | ARI | Tokens |
|---|---|---|---|---|---|---|
| baseline (best fixed setting) | – | – | 0.948 | 0.938 | 0.642 | 0 |
| Claude Sonnet | | | | | | |
| Qwen3.8-27B | | | | | | |
