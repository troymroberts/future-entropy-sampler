#!/usr/bin/env python3
"""Long-form (~5000 word) A/B/C/D test of the future-entropy sampler.

Four arms, same prompt and seed. The 'uniform' arm is the null hypothesis:
score_temp=50 makes the blended score ~uniform over min-p-viable candidates,
i.e. maximum diversity WITHOUT the future-entropy lookahead information.
If 'fe10' doesn't beat 'uniform' on quality, the lookahead isn't earning
its compute.
"""
import json
import time
import urllib.request

URL = "http://localhost:8100/v1/chat/completions"
OUT = "/work/out/longform"

PROMPT = (
    "Write a short story of approximately 5000 words about a cartographer who "
    "discovers a door that appears on every map she draws, but exists in no "
    "territory she has ever surveyed. Structure it in numbered chapters. Take "
    "your time developing character, place, and consequence; give it a real "
    "ending, not a trailing off. Write the complete story in this single response."
)

ARMS = [
    ("baseline", {"alpha": -1.0}),
    ("fe10",     {"alpha": 1.0}),
    ("uniform",  {"alpha": 1.0, "score_temp": 50.0}),
    ("wave",     {"alpha": 0.3, "wave_amp": 0.7, "wave_period": 120.0}),
]

import os
os.makedirs(OUT, exist_ok=True)

for name, knobs in ARMS:
    body = {
        "messages": [{"role": "user", "content": PROMPT}],
        "max_tokens": 9000,
        "seed": 42,
        **knobs,
    }
    t0 = time.time()
    req = urllib.request.Request(
        URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=7200) as r:
            resp = json.load(r)
    except Exception as e:
        print(f"ARM_ERROR {name}: {e}", flush=True)
        continue
    dt = time.time() - t0
    text = resp["choices"][0]["message"]["content"]
    usage = resp["usage"]
    words = len(text.split())
    with open(f"{OUT}/{name}.json", "w") as f:
        json.dump({"arm": name, "knobs": knobs, "usage": usage,
                   "seconds": round(dt, 1),
                   "finish_reason": resp["choices"][0]["finish_reason"]}, f, indent=2)
    with open(f"{OUT}/{name}.txt", "w") as f:
        f.write(text)
    print(f"ARM_DONE {name}: {words} words, {usage['completion_tokens']} toks, "
          f"{dt/60:.1f} min, finish={resp['choices'][0]['finish_reason']}", flush=True)

print("ALL_DONE", flush=True)
