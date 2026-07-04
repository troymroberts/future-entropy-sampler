#!/usr/bin/env python3
"""Aggregate judge score files into per-config results.

Judges write score_<pid>.json files:
  {"<pid>": {"R": {"criterion": score, ...}, "S": {...}, "T": {...}}, ...}
Negative criteria are inverted (20 - score) before averaging, matching the
bench's convention that its composite rewards the absence of flaws.
"""
import json
import os
from collections import defaultdict

BASE = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad"
OUT = f"{BASE}/judge_eqbench"

NEG = {c.strip().lower() for c in open(
    f"{BASE}/creative-writing-bench/data/negative_criteria.txt")}

mapping = json.load(open(f"{OUT}/mapping.json"))
per_config = defaultdict(list)          # config -> [piece_score, ...]
per_config_cat = defaultdict(lambda: defaultdict(list))  # config -> category -> scores
neg_raw = defaultdict(list)             # config -> raw negative-criterion scores
cats = {}
gen = f"{BASE}/eqbench_gen"
for pid in mapping:
    j = json.load(open(f"{gen}/baseline/{pid}.json"))
    cats[pid] = j["category"]

n_files = 0
for fn in sorted(os.listdir(OUT)):
    if not fn.startswith("score_"):
        continue
    n_files += 1
    data = json.load(open(f"{OUT}/{fn}"))
    for pid, labels in data.items():
        for lab, crit_scores in labels.items():
            cfg = mapping[pid][lab]
            vals = []
            for crit, s in crit_scores.items():
                s = float(s)
                if crit.strip().lower() in NEG:
                    neg_raw[cfg].append(s)
                    s = 20.0 - s
                vals.append(s)
            if vals:
                piece = sum(vals) / len(vals)
                per_config[cfg].append(piece)
                per_config_cat[cfg][cats[pid]].append(piece)

print(f"score files: {n_files}\n")
print(f"{'config':<10} {'n':>4} {'composite/20':>13} {'neg-raw(bad)':>13}")
for cfg in ["baseline", "every10", "quote10"]:
    v = per_config[cfg]
    nr = neg_raw[cfg]
    print(f"{cfg:<10} {len(v):>4} {sum(v)/len(v):>13.2f} {sum(nr)/len(nr):>13.2f}")

print("\nby category (composite):")
all_cats = sorted({c for m in per_config_cat.values() for c in m})
print(f"{'category':<22}" + "".join(f"{c:>10}" for c in ["baseline", "every10", "quote10"]))
for cat in all_cats:
    row = f"{cat:<22}"
    for cfg in ["baseline", "every10", "quote10"]:
        v = per_config_cat[cfg].get(cat, [])
        row += f"{(sum(v)/len(v) if v else 0):>10.2f}"
    print(row)
