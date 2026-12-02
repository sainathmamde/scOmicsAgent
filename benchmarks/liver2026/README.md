# Held-out benchmark: human liver (CELLxGENE, published 2026-09-25)

**Why this dataset:** it was first published after the models' training cutoff (mid-2026), so the per-cell labels can't have been memorized. It's primary human liver tissue, enriched for immune cells, 10x 3' v3, with several donors.

**Case:** 30,000 cells (stratified sample of 32,900), 13 published classes: T cell 6,631 · NK cell 4,799 · non-classical monocyte 3,952 · CD14+ monocyte 3,829 · dendritic cell 2,418 · B cell 2,208 · cholangiocyte 1,757 · Kupffer cell 1,394 · sinusoidal endothelium 1,391 · vascular endothelium 729 · cycling myeloid 425 · hepatocyte 266 · fibroblast 201.

```bash
python benchmarks/make_case.py --h5ad https://datasets.cellxgene.cziscience.com/8e0fcb64-735c-4fcb-a74b-12a3518683d1.h5ad --name liver2026
python benchmarks/run_baseline.py --case data/liver2026_case.json --panel benchmarks/panels/liver2026.json
python benchmarks/run_repeats.py --case data/liver2026_case.json --n 5 --setups sonnet,sonnet+opus
```

The agents receive the goal plus the 13 published label names. They aren't told which cells are which, or any marker genes, resolution or thresholds.

## Baseline (no LLM, no batch correction)

Fixed pipeline with an expert marker panel (`benchmarks/panels/liver2026.json`), resolutions scanned:

| Resolution | Clusters | ARI | Accuracy | Macro-F1 |
|---|---|---|---|---|
| 0.3 | 20 | 0.567 | 0.735 | 0.691 |
| 0.6 | 25 | 0.562 | 0.784 | 0.802 |
| **1.0** | 29 | 0.463 | **0.804** | **0.852** |
| 1.5 | 35 | 0.386 | 0.779 | 0.850 |
| 2.0 | 40 | 0.353 | 0.767 | 0.832 |

Weakest class: non-classical monocytes (recall 0.46), confused with CD14+ monocytes and NK cells (FCGR3A/CD16 is shared).

## Round 1: agents without batch correction (Dec 1, 2026)

| Setup | n | Approved | Accuracy | Macro-F1 | ARI | Cost/run |
|---|---|---|---|---|---|---|
| Baseline (res 1.0) | – | – | **0.804** | **0.852** | 0.463 | $0 |
| Sonnet 5.5 | 3 | 0/3 | 0.734 ± 0.060 | 0.696 ± 0.102 | 0.539 ± 0.080 | $2.06 |
| Sonnet 5.5 + Opus 5.5 reviewer | 3 | 0/3 | 0.664 ± 0.051 | 0.579 ± 0.114 | 0.568 ± 0.021 | $2.33 |

**Below baseline on the held-out data.** What it shows:
- **Better clustering, worse labels.** The agents' clusters match the published groups better than the baseline's (ARI 0.54–0.57 vs 0.46), but accuracy is lower. The annotation tool gives one label per cluster. Agents told there are 13 types aim for about 13 clusters, so clusters that mix two types (likely the monocyte subtypes, and NK vs T) lose the minority type completely. The baseline avoids this by over-clustering (29 clusters).
- **Donor effects weren't handled.** The dataset has several donors and the toolkit had no batch correction, which may split or blur clusters.
- **The reviewer was right every time.** It approved none of the six runs, consistent with their below-baseline accuracy. That's a contrast with PBMC 3k, where approval didn't track accuracy.
- **Cost** was 4–8× a PBMC run ($1.08–3.96), from long tool outputs at 20–40 clusters and three review rounds per run.

**Changes since round 1:** batch correction (`integrate`: harmony, mnn, combat, scanorama, bbknn, each with a batch-mixing check); the case keeps donor and sample columns so the agents can see them; prompt caching and shorter tool outputs to cut cost.

## Does batch correction help the baseline? (Dec 1, 2026)

Same fixed pipeline and marker panel, with `integrate` on `donor_id` (6 donors) before clustering; best resolution of 0.3–2.0:

| Method | Mixing (0.372 before) | Best res | Accuracy | Macro-F1 | ARI |
|---|---|---|---|---|---|
| none | – | 1.0 | 0.804 | 0.852 | 0.463 |
| harmony | 0.587 | 2.0 | 0.798 | **0.865** | 0.364 |
| mnn | 0.513 | 2.0 | 0.768 | 0.839 | 0.330 |
| combat | 0.214 (worse; flagged) | 2.0 | 0.806 | 0.846 | 0.258 |
| scanorama | 0.532 | 2.0 | 0.752 | 0.798 | 0.133 |
| bbknn | ~1 (by construction) | 1.5 | 0.797 | 0.851 | 0.378 |

**Donor effects are moderate and aren't the bottleneck.** No method moves accuracy by more than a couple of points. What does matter is resolution: almost every best result came at 2.0 (about 40 clusters), because one-label-per-cluster annotation needs pure clusters. The agents in round 1 aimed for about 13 clusters (one per published type) and merged types. Next fix: let agents split mixed clusters (`refine_clusters`) and tell them several clusters may share a label.

## Rounds 2–4: what changed and what it did (Dec 1, 2026)

Accuracy / macro-F1 per run (baseline 0.804 / 0.852). The agents are told the 13 label names only.

| Round | What was added | Sonnet 5.5 | Opus 5.5 |
|---|---|---|---|
| 1 | — | 0.802 / 0.814 · 0.707 / 0.644 · 0.692 / 0.631 | (Opus as reviewer only: 0.632 / 0.567 · 0.638 / 0.471 · 0.723 / 0.699) |
| 2 | batch correction, `refine_clusters`, "purer clusters" guidance, prompt caching | 0.705 / 0.781 | – |
| 3 | tissue panel required; allowed labels enforced | 0.761 / 0.808 · 0.706 / 0.689 | **0.816 / 0.857** · 0.798 / 0.776 |
| 4 | sc-best-practices tools (MAD QC, doublets, deviance genes, resolution scan, marker evidence for reviewer) | 0.714 / 0.630 · *no labels* | 0.778 / 0.758 · 0.804 / 0.826 |

Cost per run: round 1 $1.08–3.96; from round 2 (caching) Sonnet $0.83–1.02, Opus $1.46–2.07.

**What we learned**
1. **On unseen data the executor's model matters most.** Opus is at or above the baseline's accuracy in 3 of 4 runs, and one run beat the baseline on both metrics (0.816 / 0.857). Sonnet stays 4–10 points below. On PBMC 3k, which the models have likely seen, Sonnet was enough.
2. **Trace audits drove the fixes.** Reading the logs showed the round-1 agents lowering resolution toward one cluster per expected type (one run called `cluster` 38 times), every run trying the built-in PBMC-leaning panel first, and Opus inventing labels outside the 13 allowed (plasma cell, mast cell, tuft cell). Each became a tool or prompt change.
3. **Best-practice tools didn't improve scores yet.** Round 4 matches round 3 within noise (n = 2) and costs more per run, from extra steps. They're kept because they're the correct analysis (doublets, per-sample QC); their value should show on messier data.
4. **The reviewer is now too strict to grade runs.** It approved none of 15 liver runs, including the one that beat the baseline. Approval needs recalibrating so it separates good runs from bad.
5. **A scoring gap found and fixed.** One round-4 run ended unlabeled after `refine_clusters` (which cleared labels). It had been dropped from averages, which inflated them. Unlabeled runs now score 0, and refined sub-clusters keep their parent label until re-annotated.

**Next:** recalibrate reviewer approval against marker evidence; n ≥ 5 Opus runs for a stable estimate; R-backed tools (scDblFinder, Seurat RPCA, SingleR); scBench for a cross-agent comparison.
