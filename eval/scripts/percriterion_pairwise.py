#!/usr/bin/env python3
"""Per-criterion breakdown of the Phase-A pairwise verdicts.

For each criterion field in each verdict: +count signed toward our config
(positive = ours beat official gemma-4-31b on that criterion). Reports mean
signed margin and win rate per criterion per config — negative rows are
regressions vs the official pieces.
"""
import json
import os
import re
from collections import defaultdict

BASE = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad/pairwise_a"
CONFIGS = ["baseline", "every10", "quote10"]
VERDICT_RE = re.compile(r"^(A0493|A0488)(\++)$")

# judges used slightly varying key names for the last two criteria; canonicalize
CANON = {
    "character_authenticity_insight": "character_authenticity",
    "interesting_original": "interesting_original",
    "writing_quality": "writing_quality",
    "coherence": "coherence",
    "instruction_following": "instruction_following",
    "world_and_atmosphere": "world_atmosphere",
    "world_atmosphere": "world_atmosphere",
    "avoids_cliches": "avoids_cliches",
    "avoids_flowery_verbosity": "avoids_verbosity",
    "avoids_verbosity": "avoids_verbosity",
    "avoids_vocab_maxxing": "avoids_verbosity",
    "avoids_gratuitous_metaphor": "avoids_poetic_overload",
    "avoids_poetic_overload": "avoids_poetic_overload",
    "avoids_metaphor_poetic_overload": "avoids_poetic_overload",
}

def canon(key):
    k = key.strip().lower()
    if k in CANON:
        return CANON[k]
    for base, c in CANON.items():
        if base in k or k in base:
            return c
    return None

acc = defaultdict(lambda: defaultdict(lambda: [0, 0, 0]))  # cfg -> crit -> [signed_sum, wins, n]
unmapped = defaultdict(int)

for pid in os.listdir(BASE):
    d = os.path.join(BASE, pid)
    if not os.path.isdir(d):
        continue
    for cfg in CONFIGS:
        for order in ("ab", "ba"):
            path = f"{d}/verdict_{cfg}_{order}.json"
            if not os.path.exists(path):
                continue
            try:
                v = json.load(open(path))
            except Exception:
                continue
            ours = "A0493" if order == "ab" else "A0488"
            for key, val in v.items():
                if not isinstance(val, str):
                    continue
                m = VERDICT_RE.match(val.strip())
                if not m:
                    continue
                c = canon(key)
                if c is None:
                    unmapped[key.strip().lower()] += 1
                    continue
                plus = len(m.group(2))
                signed = plus if m.group(1) == ours else -plus
                a = acc[cfg][c]
                a[0] += signed
                a[1] += 1 if signed > 0 else 0
                a[2] += 1

crits = ["character_authenticity", "interesting_original", "writing_quality",
         "coherence", "instruction_following", "world_atmosphere",
         "avoids_cliches", "avoids_verbosity", "avoids_poetic_overload"]

print("mean signed margin per criterion (positive = ours beats official; 'avoids_*' negative = MORE slop than official)\n")
print(f"{'criterion':<26}" + "".join(f"{c:>12}" for c in CONFIGS))
for cr in crits:
    row = f"{cr:<26}"
    for cfg in CONFIGS:
        s, w, n = acc[cfg][cr]
        row += f"{(s/n if n else 0):>+12.2f}"
    print(row)
print()
print(f"{'criterion (win rate)':<26}" + "".join(f"{c:>12}" for c in CONFIGS))
for cr in crits:
    row = f"{cr:<26}"
    for cfg in CONFIGS:
        s, w, n = acc[cfg][cr]
        row += f"{(w/n if n else 0):>12.2f}"
    print(row)
if unmapped:
    print("\nunmapped keys:", dict(list(unmapped.items())[:8]))
