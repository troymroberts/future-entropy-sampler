#!/usr/bin/env python3
"""Build Phase-A pairwise matchup files: our 3 configs vs official
gemma-4-31b-it stored pieces, both presentation orders, using the bench's
pairwise prompt verbatim. One directory per prompt_id containing 6 filled
matchup files + an answers scaffold.
"""
import json
import os
import zipfile

BASE = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad"
BENCH = f"{BASE}/creative-writing-bench"
GEN = f"{BASE}/eqbench_gen"
OUT = f"{BASE}/pairwise_a"
CONFIGS = ["baseline", "every10", "quote10"]

template = open(f"{BENCH}/data/pairwise_prompt.txt").read()
runs = json.load(zipfile.ZipFile(f"{BENCH}/creative_bench_runs.zip").open("creative_bench_runs.json"))
official = runs["run1__google_gemma-4-31b-it"]["creative_tasks"]["1"]

os.makedirs(OUT, exist_ok=True)
n = 0
for pid in sorted(official, key=int):
    item = official[pid]
    mod = item["seed_modifiers"][0]
    off_text = item["results_by_modifier"][mod]["model_response"].strip()
    os.makedirs(f"{OUT}/{pid}", exist_ok=True)
    for cfg in CONFIGS:
        ours = json.load(open(f"{GEN}/{cfg}/{pid}.json"))
        our_text = ours["text"].strip()
        wp = ours["writing_prompt"]
        for order in ("ab", "ba"):
            # order 'ab': ours in slot A0493, official in slot A0488; 'ba' swapped
            a, b = (our_text, off_text) if order == "ab" else (off_text, our_text)
            filled = (template
                      .replace("{writing_prompt}", wp)
                      .replace("{model_a_analysis}", a)
                      .replace("{model_b_analysis}", b))
            with open(f"{OUT}/{pid}/match_{cfg}_{order}.txt", "w") as f:
                f.write(filled)
            n += 1
print(f"built {n} matchup files in {OUT}")
