#!/usr/bin/env python3
"""Chapter-length dialogue test of sentence-boundary future-entropy.

Four arms, same prompt/seed, min_tokens=4500 to defeat the ~2100-word
self-stop (EOG masked until floor). Chapter framing matches the intended
novel-pipeline use: the model ends a chapter, not a story.

  baseline — plain temp+min-p sampling, no lookahead at all
  sb06     — entropy lookahead ONLY at sentence starts, alpha=0.6
  sb10     — entropy lookahead ONLY at sentence starts, alpha=1.0
  every10  — every-token lookahead alpha=1.0 (the arm that lost the last
             blind eval; control for whether dialogue changes its behavior)
"""
import json
import os
import time
import urllib.request

URL = "http://localhost:8100/v1/chat/completions"
OUT = "/work/out/chapter2"

PROMPT = (
    "Write Chapter One of a literary novel. Premise: the night before their "
    "childhood home is sold, two estranged adult siblings meet to divide what is "
    "left of the contents — June, who stayed for years to care for their dying "
    "mother, and Theo, who left at eighteen and built a life elsewhere. The "
    "chapter should be carried almost entirely by dialogue: long, charged "
    "exchanges full of subtext, deflection, interruption, and things almost "
    "said. Let specific objects in the house set off each exchange. Both "
    "siblings should be sympathetic, and both should be wrong about something "
    "important. This is Chapter One of a novel, not a complete story: do not "
    "resolve the conflict, do not write a reconciliation, and end the chapter "
    "at a natural scene break with the tension unresolved. The chapter should "
    "be at least 4,000 words."
)

# distinct seed per arm: with a shared seed the sentence-mode arms consume the
# RNG stream identically until an alpha difference flips a choice, yielding
# 1500-word verbatim shared prefixes that break judge independence
ARMS = [
    ("baseline", {"alpha": -1.0, "seed": 101}),
    ("sb06",     {"alpha": 0.6, "fe_mode": "sentence", "seed": 102}),
    ("sb10",     {"alpha": 1.0, "fe_mode": "sentence", "seed": 103}),
    ("every10",  {"alpha": 1.0, "fe_mode": "every", "seed": 104}),
]

os.makedirs(OUT, exist_ok=True)

for name, knobs in ARMS:
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 8000,
        "min_tokens": 4500,
        **knobs,
    }
    t0 = time.time()
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=10800) as r:
            resp = json.load(r)
    except Exception as e:
        print(f"ARM_ERROR {name}: {e}", flush=True)
        continue
    dt = time.time() - t0
    text = resp["choices"][0]["message"]["content"]
    usage = resp["usage"]
    sampler = resp.get("sampler", {})
    words = len(text.split())
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump({"arm": name, "knobs": knobs, "usage": usage,
                   "sampler": sampler, "seconds": round(dt, 1),
                   "finish_reason": resp["choices"][0]["finish_reason"]}, f, indent=2)
    with open(f"{OUT}/{name}.txt", "w") as f:
        f.write(text)
    print(f"ARM_DONE {name}: {words} words, {usage['completion_tokens']} toks, "
          f"{sampler.get('boundary_steps')} boundary steps, {dt/60:.1f} min, "
          f"finish={resp['choices'][0]['finish_reason']}", flush=True)

print("ALL_DONE", flush=True)
