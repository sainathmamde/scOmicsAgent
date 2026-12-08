"""Reward-guided selection: use the label-free reward to choose among candidate analyses.

Two uses:
  offline_best_of_n  Free. Given several finished runs per setup with their reward and true
                     accuracy, ask: if we had run k of them and kept the highest-reward one, how
                     accurate would the kept result be, versus picking at random (the expected
                     accuracy of a single run) and versus an oracle that knows the labels?
  BestOfN            Online. Runs an orchestrator N times, scores each result with the reward,
                     keeps the best. Drop-in replacement for an Orchestrator in run_benchmark.
"""
from __future__ import annotations

import itertools
import json
import shutil
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd


def offline_best_of_n(df: pd.DataFrame, group_cols=("case", "setup"), reward_col="reward",
                      acc_col="accuracy", ks=None) -> pd.DataFrame:
    """For each group and k, average over all k-subsets of runs:
    selected = accuracy of the max-reward run; random = mean accuracy in the subset;
    oracle = max accuracy in the subset. Gain = selected - random."""
    rows = []
    for key, g in df.dropna(subset=[reward_col, acc_col]).groupby(list(group_cols)):
        acc, rew = g[acc_col].to_numpy(float), g[reward_col].to_numpy(float)
        n = len(g)
        for k in (ks or range(1, n + 1)):
            if k > n:
                continue
            sel, rnd, orc = [], [], []
            for idx in itertools.combinations(range(n), k):
                idx = list(idx)
                best = idx[int(np.argmax(rew[idx]))]
                sel.append(acc[best])
                rnd.append(acc[idx].mean())
                orc.append(acc[idx].max())
            rows.append({**dict(zip(group_cols, key if isinstance(key, tuple) else (key,))), "k": k, "n_runs": n,
                         "selected": round(float(np.mean(sel)), 4), "random": round(float(np.mean(rnd)), 4),
                         "oracle": round(float(np.mean(orc)), 4),
                         "gain_vs_random": round(float(np.mean(sel) - np.mean(rnd)), 4),
                         "share_of_oracle_gain": (round(float((np.mean(sel) - np.mean(rnd)) /
                                                              (np.mean(orc) - np.mean(rnd))), 3)
                                                  if np.mean(orc) > np.mean(rnd) else None)})
    return pd.DataFrame(rows)


@dataclass
class BestOfN:
    """Run `make_orchestrator(dir)` n times and keep the result with the highest reward.

    The chosen candidate's outputs are copied to out_dir; all candidates' traces are concatenated
    into out_dir/trace.jsonl so cost accounting covers every candidate; selection.json records
    each candidate's reward and which was kept.
    """
    make_orchestrator: object
    out_dir: Path
    n: int = 3
    batch_key: str | None = None
    stop_at_reward: float | None = None   # stop early once a candidate reaches this reward
    reference: object = None              # 'panglaodb', a GMT path or dict: judge labels against it

    def run(self, data_path: str, goal: str, allowed_labels: list | None = None):
        import anndata as ad
        from .reward import compute_reward, panel_from_run
        out = Path(self.out_dir)
        out.mkdir(parents=True, exist_ok=True)
        cands, results = [], []
        n_loaded = ad.read_h5ad(data_path, backed="r").n_obs
        from .knowledge import load_reference
        ref = load_reference(self.reference)
        for i in range(self.n):
            d = out / f"candidate{i + 1}"
            orch = self.make_orchestrator(d)
            try:
                res = orch.run(data_path, goal, allowed_labels=allowed_labels)
            except TypeError:
                res = orch.run(data_path, goal)
            results.append(res)
            r = {"candidate": i + 1, "approved": res.approved, "reward": 0.0}
            if (d / "processed.h5ad").exists():
                a = ad.read_h5ad(d / "processed.h5ad")
                ev = [json.loads(l) for l in (d / "trace.jsonl").read_text().splitlines()] \
                    if (d / "trace.jsonl").exists() else []
                bk = self.batch_key if self.batch_key and self.batch_key in a.obs else None
                rr = compute_reward(a, panel_from_run(a, ev), allowed_labels, n_loaded, bk, reference=ref)
                r.update(reward=rr["reward"], components=rr["components"], gates_failed=rr["gates_failed"])
            cands.append(r)
            if self.stop_at_reward is not None and r["reward"] >= self.stop_at_reward:
                break
        best = max(range(len(cands)), key=lambda j: cands[j]["reward"])
        bd = out / f"candidate{best + 1}"
        for f in bd.iterdir():
            if f.is_file() and f.name != "trace.jsonl":
                shutil.copy2(f, out / f.name)
        with (out / "trace.jsonl").open("w") as fh:
            for c in range(len(cands)):
                t = out / f"candidate{c + 1}" / "trace.jsonl"
                if t.exists():
                    fh.write(t.read_text())
        (out / "selection.json").write_text(json.dumps({"kept": best + 1, "candidates": cands}, indent=2, default=str))
        chosen = results[best]
        tokens = {k: sum(r.tokens.get(k, 0) for r in results) for k in results[0].tokens}
        chosen.tokens = tokens
        chosen.out_dir = out
        return chosen
