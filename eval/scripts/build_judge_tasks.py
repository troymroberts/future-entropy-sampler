#!/usr/bin/env python3
"""Build blind judge bundles from EQ-Bench generations.

For each of the 32 prompts: shuffle the 3 configs behind labels R/S/T
(per-prompt shuffle, mapping saved separately), and emit one bundle file
containing the writing prompt + the three pieces + the scoring rubric.
A judge agent scores each piece independently on the bench criteria (0-20).
"""
import json
import os
import random

BASE = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad"
GEN = f"{BASE}/eqbench_gen"
OUT = f"{BASE}/judge_eqbench"
CONFIGS = ["baseline", "every10", "quote10"]
LABELS = ["R", "S", "T"]

criteria = open(f"{BASE}/creative-writing-bench/data/creative_writing_criteria.txt").read().strip()

random.seed(20260704)
os.makedirs(OUT, exist_ok=True)
mapping = {}

prompt_ids = sorted(os.listdir(f"{GEN}/baseline"), key=lambda x: int(x.split(".")[0]))
for fn in prompt_ids:
    pid = fn.split(".")[0]
    items = {c: json.load(open(f"{GEN}/{c}/{fn}")) for c in CONFIGS}
    order = CONFIGS[:]
    random.shuffle(order)
    mapping[pid] = dict(zip(LABELS, order))
    wp = items["baseline"]["writing_prompt"]
    parts = [
        f"# Prompt {pid}: {items['baseline']['title']} ({items['baseline']['category']})",
        "",
        "## Writing prompt given to all three test models",
        "", wp, "",
    ]
    for lab in LABELS:
        it = items[mapping[pid][lab]]
        parts += [f"## Piece {lab}", "", it["text"].strip(), "", f"[END OF PIECE {lab}]", ""]
    parts += [
        "## Scoring criteria (score each 0-20; for the criteria in the NEGATIVE list,",
        "a HIGH score means the flaw is strongly present)", "", criteria, "",
        "NEGATIVE criteria (high = bad): Meandering, Weak Dialogue, Tell-Don't-Show, "
        "Unsurprising or Uncreative, Amateurish, Purple Prose, Overwrought, "
        "Incongruent Ending Positivity, Unearned Transformations", "",
    ]
    with open(f"{OUT}/bundle_{pid}.md", "w") as f:
        f.write("\n".join(parts))

with open(f"{OUT}/mapping.json", "w") as f:
    json.dump(mapping, f, indent=1)
print(f"built {len(prompt_ids)} bundles in {OUT}")
