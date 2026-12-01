"""Find CELLxGENE datasets that make good held-out benchmarks.

Lists public, author-annotated human datasets from the CELLxGENE Discover curation API,
filtered for benchmarking: published after a cutoff date (so a model trained before
then cannot have memorized the labels), healthy tissue, 10x, one main tissue, and a
manageable size. Prints the best candidates with their download URLs.

Usage:
  python benchmarks/find_cellxgene.py                         # published after 2026-07-01
  python benchmarks/find_cellxgene.py --after 2026-07-01 --min-cells 3000 --max-cells 40000
  python benchmarks/find_cellxgene.py --any-disease --organism "Mus musculus"
"""
import argparse
import json
import urllib.request

API = "https://api.cellxgene.cziscience.com/curation/v1/datasets"


def labels(items):
    return [x.get("label", "") for x in (items or []) if isinstance(x, dict)]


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
        rows.append({"published": pub, "cells": n, "n_types": len(types), "tissue": ", ".join(tissues[:3]),
                     "assay": ", ".join(assays[:2]), "title": (d.get("title") or "")[:80],
                     "size_mb": round((size or 0) / 1e6), "url": url, "cell_types": types,
                     "citation": (d.get("citation") or "")[:200],
                     "explorer": d.get("explorer_url", "")})

    # prefer single-tissue, moderate size, more cell types
    rows.sort(key=lambda r: (r["tissue"].count(",") > 0, -r["n_types"], abs(r["cells"] - 15000)))
    if not rows:
        print("No datasets matched. Try --after 2026-01-01, --any-disease, or wider cell limits.")
        return
    print(f"\n{len(rows)} candidates. Top {min(a.top, len(rows))}:\n")
    for i, r in enumerate(rows[: a.top], 1):
        print(f"[{i}] {r['title']}")
        print(f"    published {r['published']} | {r['cells']:,} cells | {r['n_types']} cell types | "
              f"{r['tissue']} | {r['assay']} | {r['size_mb']} MB")
        print(f"    types: {', '.join(r['cell_types'][:12])}{' ...' if r['n_types'] > 12 else ''}")
        print(f"    url: {r['url']}\n")
    with open("cellxgene_candidates.json", "w") as f:
        json.dump(rows, f, indent=1)
    print("Full list saved to cellxgene_candidates.json")


if __name__ == "__main__":
    main()
