#!/usr/bin/env python3
"""EQ-Bench iterations 2 and 3 for baseline + quote10.

Same protocol as iteration 1 (temp 0.7, min_p 0.1) but substituting
seed_modifiers[1] (iter 2) and seed_modifiers[2] (iter 3) — matching the
official gemma-4-31b-it run's per-iteration prompt variants exactly.
"""
import json
import os
import time
import urllib.request

URL = "http://localhost:8100/v1/chat/completions"
OUT_BASE = "/work/out/eqbench"

CONFIGS = [
    ("baseline", {"alpha": -1.0}),
    ("quote10",  {"alpha": 1.0, "fe_mode": "quote"}),
]

prompts = json.load(open("/work/src/creative_writing_prompts_v3.json"))

for iteration in (2, 3):
    for ci, (cfg, knobs) in enumerate(CONFIGS):
        outdir = f"{OUT_BASE}_i{iteration}/{cfg}"
        os.makedirs(outdir, exist_ok=True)
        for pid, p in prompts.items():
            out_path = f"{outdir}/{pid}.json"
            if os.path.exists(out_path):
                continue
            wp = p["writing_prompt"].replace("<SEED>", p["seed_modifiers"][iteration - 1])
            body = {
                "messages": [{"role": "user", "content": wp}],
                "max_tokens": 2400,
                "temperature": 0.7,
                "min_p": 0.1,
                "seed": 10000 * iteration + 1000 * (ci + 1) + int(pid),
                **knobs,
            }
            t0 = time.time()
            req = urllib.request.Request(
                URL, json.dumps(body).encode(), {"Content-Type": "application/json"}
            )
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    resp = json.load(r)
            except Exception as e:
                print(f"ERR i{iteration}/{cfg}/{pid}: {e}", flush=True)
                continue
            text = resp["choices"][0]["message"]["content"]
            with open(out_path, "w") as f:
                json.dump({
                    "config": cfg, "iteration": iteration, "prompt_id": pid,
                    "title": p["title"], "category": p["category"],
                    "writing_prompt": wp, "text": text,
                    "usage": resp["usage"], "sampler": resp.get("sampler", {}),
                    "seconds": round(time.time() - t0, 1),
                    "finish_reason": resp["choices"][0]["finish_reason"],
                }, f, indent=1)
            print(f"GEN i{iteration}/{cfg}/{pid}: {len(text.split())}w "
                  f"{time.time()-t0:.0f}s", flush=True)
        print(f"CONFIG_DONE i{iteration}/{cfg}", flush=True)

print("ALL_DONE", flush=True)
