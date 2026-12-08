"""A plausibility gate in the style of recent verification-gated agents, for ablations.

scAI Scientist (Ravideshik & Kellis, bioRxiv 2026) gates hypotheses on literature novelty,
cluster rarity, LLM-reported novelty/confidence, keyword specificity and falsifiability, with
convergence at V >= 0.75. None of those components looks at whether the cluster is an artifact.
For a data-only comparison we keep the two components computable from expression:
  rarity       1 - (cluster fraction / max_frac), clipped to [0, 1]   (rarer = higher)
  specificity  how distinct the cluster's program is: mean log2 fold change of its top 20
               DE genes, scaled so 4 or more maps to 1
and gate at the same 0.75. The literature and LLM self-report components can only push this
score up for a confidently written story; they carry no information about artifacts either.
"""
from __future__ import annotations

import numpy as np


def plausibility_score(adata, cluster: str, max_frac: float = 0.02, top_n: int = 20) -> dict:
    import scanpy as sc
    lab = adata.obs["leiden"].astype(str)
    m = (lab == str(cluster)).values
    rarity = float(np.clip(1 - m.mean() / max_frac, 0, 1))
    tmp = adata.copy()
    tmp.obs["_grp"] = np.where(m, "in", "out")
    sc.tl.rank_genes_groups(tmp, "_grp", groups=["in"], reference="out", method="t-test",
                            use_raw=False, layer="lognorm" if "lognorm" in tmp.layers else None, n_genes=top_n)
    lfc = sc.get.rank_genes_groups_df(tmp, group="in").head(top_n)["logfoldchanges"].to_numpy(float)
    lfc = lfc[np.isfinite(lfc)]
    specificity = float(np.clip(np.mean(lfc) / 4, 0, 1)) if len(lfc) else 0.0
    v = 0.5 * rarity + 0.5 * specificity
    return {"rarity": round(rarity, 3), "specificity": round(specificity, 3), "V": round(v, 3), "passes": v >= 0.75}
