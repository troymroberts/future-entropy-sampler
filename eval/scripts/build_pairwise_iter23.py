#!/usr/bin/env python3
"""Build pairwise matchups for iterations 2-3: baseline/quote10 vs the
official gemma-4-31b-it pieces of the SAME iteration. Mirrors build_pairwise.py.
Directories: pairwise_i<iter>/<pid>/match_<cfg>_<order>.txt
"""
import json
import os
import zipfile

BASE = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad"
BENCH = f"{BASE}/creative-writing-bench"
CONFIGS = ["baseline", "quote10"]

template = open(f"{BENCH}/data/pairwise_prompt.txt").read()
runs = json.load(zipfile.ZipFile(f"{BENCH}/creative_bench_runs.zip").open("creative_bench_runs.json"))
tasks = runs["run1__google_gemma-4-31b-it"]["creative_tasks"]

n = 0
for iteration in ("2", "3"):
    official = tasks[iteration]
    gen = f"{BASE}/eqbench_gen_i{iteration}"
    out = f"{BASE}/pairwise_i{iteration}"
    for pid in sorted(official, key=int):
        item = official[pid]
        mod = item["seed_modifiers"][0]
        off_text = item["results_by_modifier"][mod]["model_response"].strip()
        os.makedirs(f"{out}/{pid}", exist_ok=True)
        for cfg in CONFIGS:
            path = f"{gen}/{cfg}/{pid}.json"
            if not os.path.exists(path):
                print(f"MISSING generation: i{iteration}/{cfg}/{pid}")
                continue
            ours = json.load(open(path))
            our_text = ours["text"].strip()
            wp = ours["writing_prompt"]
            for order in ("ab", "ba"):
                a, b = (our_text, off_text) if order == "ab" else (off_text, our_text)
                filled = (template
                          .replace("{writing_prompt}", wp)
                          .replace("{model_a_analysis}", a)
                          .replace("{model_b_analysis}", b))
                with open(f"{out}/{pid}/match_{cfg}_{order}.txt", "w") as f:
                    f.write(filled)
                n += 1
print(f"built {n} matchup files")
