#!/usr/bin/env python3
"""Aggregate Phase-A pairwise verdicts.

Verdict fields look like {"writing_quality": "A0493+++", ...}. In order 'ab'
slot A0493 is OUR config and A0488 is official gemma-4-31b; in 'ba' swapped.
Per matchup: signed margin = sum over criteria of (+count, positive when our
piece wins). Matchup win = margin > 0.

Outputs per config: matchup win rate, mean margin, per-order split (position
bias check), and a logistic Elo delta with a 95% CI from a normal
approximation on the win rate.
"""
import json
import math
import os
import re
from collections import defaultdict

SCRATCH = "/tmp/claude-0/-root/c7a1aa5f-cf3d-41da-a3c1-8ec6cb5c4c0e/scratchpad"
BASES = [f"{SCRATCH}/pairwise_a", f"{SCRATCH}/pairwise_i2", f"{SCRATCH}/pairwise_i3"]
CONFIGS = ["baseline", "every10", "quote10"]
VERDICT_RE = re.compile(r"^(A0493|A0488)(\++)$")

stats = defaultdict(lambda: {"n": 0, "wins": 0, "ties": 0, "margins": [],
                             "by_order": defaultdict(lambda: [0, 0])})
missing = []

dirs = []
for base in BASES:
    if not os.path.isdir(base):
        continue
    for pid in sorted(os.listdir(base), key=lambda x: int(x) if x.isdigit() else 0):
        dirs.append((pid, f"{base}/{pid}"))
for pid, d in dirs:
    if not os.path.isdir(d):
        continue
    for cfg in CONFIGS:
        for order in ("ab", "ba"):
            path = f"{d}/verdict_{cfg}_{order}.json"
            if not os.path.exists(path):
                missing.append(f"{pid}/{cfg}/{order}")
                continue
            try:
                v = json.load(open(path))
            except Exception as e:
                missing.append(f"{pid}/{cfg}/{order} (parse: {e})")
                continue
            ours_slot = "A0493" if order == "ab" else "A0488"
            margin = 0
            n_crit = 0
            for key, val in v.items():
                if not isinstance(val, str):
                    continue
                m = VERDICT_RE.match(val.strip())
                if not m:
                    continue
                n_crit += 1
                plus = len(m.group(2))
                margin += plus if m.group(1) == ours_slot else -plus
            if n_crit == 0:
                missing.append(f"{pid}/{cfg}/{order} (no parseable criteria)")
                continue
            s = stats[cfg]
            s["n"] += 1
            s["margins"].append(margin)
            if margin > 0:
                s["wins"] += 1
                s["by_order"][order][0] += 1
            elif margin == 0:
                s["ties"] += 1
            s["by_order"][order][1] += 1

print(f"{'config':<10} {'n':>4} {'winrate':>8} {'ties':>5} {'mean_margin':>12} "
      f"{'ab-win':>7} {'ba-win':>7} {'elo_delta (95% CI)':>24}")
for cfg in CONFIGS:
    s = stats[cfg]
    if s["n"] == 0:
        print(f"{cfg:<10}  no verdicts yet")
        continue
    # ties count as half-wins for the Elo estimate
    p = (s["wins"] + 0.5 * s["ties"]) / s["n"]
    p = min(max(p, 1e-3), 1 - 1e-3)
    elo = 400 * math.log10(p / (1 - p))
    se = math.sqrt(p * (1 - p) / s["n"])
    lo = min(max(p - 1.96 * se, 1e-3), 1 - 1e-3)
    hi = min(max(p + 1.96 * se, 1e-3), 1 - 1e-3)
    elo_lo = 400 * math.log10(lo / (1 - lo))
    elo_hi = 400 * math.log10(hi / (1 - hi))
    mm = sum(s["margins"]) / len(s["margins"])
    ab = s["by_order"]["ab"]
    ba = s["by_order"]["ba"]
    abr = f"{ab[0]}/{ab[1]}"
    bar = f"{ba[0]}/{ba[1]}"
    print(f"{cfg:<10} {s['n']:>4} {p:>8.3f} {s['ties']:>5} {mm:>12.2f} "
          f"{abr:>7} {bar:>7} {elo:>+9.0f} ({elo_lo:+.0f}..{elo_hi:+.0f})")

if missing:
    print(f"\nmissing/unparseable: {len(missing)}")
    for m in missing[:10]:
        print(" ", m)

print("\nOfficial gemma-4-31b-it: elo 1249.63, elo_norm 1384.63.")
print("elo_delta above is OUR config relative to the official pieces under this judge.")
