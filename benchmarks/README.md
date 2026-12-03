# Benchmarks

| Script | What it does |
|---|---|
| `pbmc3k/prepare.py` | Builds the PBMC 3k case (exact raw counts + published 8-type labels) |
| `pbmc3k/run_baseline.py` | No-LLM baseline at fixed settings |
| `find_cellxgene.py` | Lists CELLxGENE datasets published **after a cutoff date** (default 2026-07-01, after the models' training cutoff), so the labels can't have been memorized |
| `make_case.py` | Turns any annotated `.h5ad` (path or URL) into a case: raw counts with gene symbols, a label CSV, and a `*_case.json` |
| `run_repeats.py` | Runs a case N times per setup; reports mean ± SD for accuracy, macro-F1, ARI, approval rate and cost |

```bash
# repeats on PBMC 3k
python benchmarks/run_repeats.py --case pbmc3k --n 5 --setups sonnet,sonnet+opus --budget 5

# a held-out dataset published after the training cutoff
python benchmarks/find_cellxgene.py
python benchmarks/make_case.py --h5ad <url from the list> --name heldout1
python benchmarks/run_repeats.py --case data/heldout1_case.json --n 3 --budget 5
```

Cost per run is computed from each run's `trace.jsonl` token counts at the prices in `scomicsagent/evaluate.py: PRICES`.

By default `make_case.py` gives the agents the published label names (they are not told which cells are which), so names line up with the answer key. Use `--no-vocab` for the harder version, where the agents name types freely and names are fuzzy-matched.
