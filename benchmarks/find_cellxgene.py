"""Find CELLxGENE datasets that make good held-out benchmarks.

Lists public, author-annotated human datasets from the CELLxGENE Discover curation API,
filtered for benchmarking: published after a cutoff date (so a model trained before
then cannot have memorized the labels), healthy tissue, 10x, one main tissue, and a
manageable size. Prints the best candidates with their download URLs.

Usage:
  python benchmarks/find_cellxgene.py                         # published after 2026-07-01
  python benchmarks/find_cellxgene.py --after 2026-07-01 --min-cells 3000 --max-cells 40000
  python benchmarks/find_cellxgene.py --any-disease --organism "Mus musculus"
  python benchmarks/find_cellxgene.py --aging --min-cells 50000 --max-cells 500000 --after 2024-01-01
  python benchmarks/find_cellxgene.py --aging --organism "Mus musculus" --min-cells 50000 --max-cells 500000

--aging keeps datasets whose donors span young and old ages (human: under 40 and over 65 years;
mouse: 6 months or younger and 18 months or older), parsed from the development-stage labels,
and ranks them by number of donors and age span. Pairs of datasets from the same tissue are listed
at the end: one to discover aging changes in, one to test whether they replicate.
"""
import argparse
import json
import re
import urllib.request
from collections import defaultdict

API = "https://api.cellxgene.cziscience.com/curation/v1/datasets"


def labels(items):
    return [x.get("label", "") for x in (items or []) if isinstance(x, dict)]


def age_years(label: str):
    """'62-year-old stage' -> 62; '80 year-old and over stage' -> 80; '18-month-old stage' -> 1.5;
    '8-week-old stage' -> 0.15; anything else (e.g. 'adult stage') -> None."""
    low = label.lower()
    dec = ["first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth"]
    m = re.search(r"(" + "|".join(dec) + r") decade", low)
    if m:  # 'sixth decade stage' = 50-59 years
        return dec.index(m.group(1)) * 10 + 5.0
    m = re.search(r"(\d+(?:\.\d+)?)[- ](year|month|week|day)", low)
    if not m:
        return None
    v = float(m.group(1))
    return {"year": v, "month": v / 12, "week": v / 52, "day": v / 365}[m.group(2)]


def h5ad_url(d):
    for a in d.get("assets") or []:
        if str(a.get("filetype", "")).upper() == "H5AD":
            return a.get("url"), a.get("filesize")
    return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--after", default="2026-07-01", help="Only datasets first published on/after this date")
    ap.add_argument("--organism", default="Homo sapiens")
    ap.add_argument("--min-cells", type=int, default=3000)
    ap.add_argument("--max-cells", type=int, default=40000)
    ap.add_argument("--min-types", type=int, default=6)
    ap.add_argument("--max-types", type=int, default=30)
    ap.add_argument("--any-disease", action="store_true", help="Allow non-normal tissue")
    ap.add_argument("--top", type=int, default=15)
    ap.add_argument("--aging", action="store_true", help="require young and old donors; rank by donors and age span")
    ap.add_argument("--keyword", default="", help="comma list; keep datasets whose title or collection mentions one")
    a = ap.parse_args()

    print(f"Fetching dataset list from {API} ...")
    with urllib.request.urlopen(API, timeout=120) as r:
        data = json.load(r)
    print(f"{len(data)} datasets on CELLxGENE")

    rows = []
    for d in data:
        pub = str(d.get("published_at") or "")[:10]
        if not pub or pub < a.after:
            continue
        if a.organism not in labels(d.get("organism")):
            continue
        n = d.get("cell_count") or 0
        if not (a.min_cells <= n <= a.max_cells):
            continue
        dis = labels(d.get("disease"))
        if not a.any_disease and dis != ["normal"]:
            continue
        assays = labels(d.get("assay"))
        if not any("10x" in s for s in assays):
            continue
        types = labels(d.get("cell_type"))
        if not (a.min_types <= len(types) <= a.max_types):
            continue
        tissues = labels(d.get("tissue"))
        url, size = h5ad_url(d)
        if not url:
            continue
        text = f"{d.get('title', '')} {d.get('collection_name', '')}".lower()
        if a.keyword and not any(k.strip().lower() in text for k in a.keyword.split(",")):
            continue
        ages = sorted(x for x in (age_years(l) for l in labels(d.get("development_stage"))) if x is not None)
        donors = len(d.get("donor_id") or [])
        if a.aging:
            young, old = (40, 65) if a.organism == "Homo sapiens" else (0.5, 1.5)
            if not ages or ages[0] > young or ages[-1] < old:
                continue
        rows.append({"age_min": ages[0] if ages else None, "age_max": ages[-1] if ages else None,
                     "n_ages": len(ages), "donors": donors, "tissues": tissues,"published": pub, "cells": n, "n_types": len(types), "tissue": ", ".join(tissues[:3]),
                     "assay": ", ".join(assays[:2]), "title": (d.get("title") or "")[:80],
                     "size_mb": round((size or 0) / 1e6), "url": url, "cell_types": types,
                     "citation": (d.get("citation") or "")[:200],
                     "explorer": d.get("explorer_url", "")})

    if a.aging:  # more donors and more distinct ages first
        rows.sort(key=lambda r: (r["tissue"].count(",") > 0, -r["donors"], -r["n_ages"]))
    else:  # prefer single-tissue, moderate size, more cell types
        rows.sort(key=lambda r: (r["tissue"].count(",") > 0, -r["n_types"], abs(r["cells"] - 15000)))
    if not rows:
        print("No datasets matched. Try --after 2026-01-01, --any-disease, or wider cell limits.")
        return
    print(f"\n{len(rows)} candidates. Top {min(a.top, len(rows))}:\n")
    for i, r in enumerate(rows[: a.top], 1):
        print(f"[{i}] {r['title']}")
        print(f"    published {r['published']} | {r['cells']:,} cells | {r['n_types']} cell types | "
              f"{r['tissue']} | {r['assay']} | {r['size_mb']} MB")
        if r["age_min"] is not None:
            unit = "y" if a.organism == "Homo sapiens" else "mo"
            f = (lambda x: x) if unit == "y" else (lambda x: x * 12)
            print(f"    donors {r['donors']} | ages {f(r['age_min']):.0f}-{f(r['age_max']):.0f} {unit} "
                  f"({r['n_ages']} distinct)")
        print(f"    types: {', '.join(r['cell_types'][:12])}{' ...' if r['n_types'] > 12 else ''}")
        print(f"    url: {r['url']}\n")
    if a.aging:
        by_tissue = defaultdict(list)
        for i, r in enumerate(rows, 1):
            for t in r["tissues"][:1]:
                by_tissue[t].append(i)
        pairs = {t: ix for t, ix in by_tissue.items() if len(ix) >= 2}
        if pairs:
            print("Tissues with 2+ aging datasets (discover in one, replicate in another):")
            for t, ix in sorted(pairs.items(), key=lambda kv: -len(kv[1])):
                print(f"  {t}: candidates {ix[:6]}")
    with open("cellxgene_candidates.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("Full list saved to cellxgene_candidates.json")


if __name__ == "__main__":
    main()
