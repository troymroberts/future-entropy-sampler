#!/usr/bin/env python3
"""EQ-Bench creative-writing-v3 prompts through the future-entropy server.

3 configs x 32 prompts, one iteration (seed_modifiers[0] substituted for
<SEED>). Sampling matches bench convention: temperature 0.7, min_p 0.1.
Judging happens separately (Opus subagents against the bench rubric).
"""
import json
import os
import time
import urllib.request

URL = "http://localhost:8100/v1/chat/completions"
OUT = "/work/out/eqbench"

CONFIGS = [
    ("baseline", {"alpha": -1.0}),
    ("every10",  {"alpha": 1.0, "fe_mode": "every"}),
    ("quote10",  {"alpha": 1.0, "fe_mode": "quote"}),
]

prompts = json.load(open("/work/src/creative_writing_prompts_v3.json"))
os.makedirs(OUT, exist_ok=True)

for ci, (cfg, knobs) in enumerate(CONFIGS):
    os.makedirs(f"{OUT}/{cfg}", exist_ok=True)
    for pid, p in prompts.items():
        out_path = f"{OUT}/{cfg}/{pid}.json"
        if os.path.exists(out_path):
            continue  # resumable
        wp = p["writing_prompt"].replace("<SEED>", p["seed_modifiers"][0])
        body = {
            "messages": [{"role": "user", "content": wp}],
            "max_tokens": 2400,
            "temperature": 0.7,
            "min_p": 0.1,
            "seed": 1000 * (ci + 1) + int(pid),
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
            print(f"ERR {cfg}/{pid}: {e}", flush=True)
            continue
        text = resp["choices"][0]["message"]["content"]
        with open(out_path, "w") as f:
            json.dump({
                "config": cfg, "prompt_id": pid, "title": p["title"],
                "category": p["category"], "writing_prompt": wp, "text": text,
                "usage": resp["usage"], "sampler": resp.get("sampler", {}),
                "seconds": round(time.time() - t0, 1),
                "finish_reason": resp["choices"][0]["finish_reason"],
            }, f, indent=1)
        print(f"GEN {cfg}/{pid} ({p['title']}): {len(text.split())}w "
              f"{resp['usage']['completion_tokens']}t "
              f"b={resp.get('sampler', {}).get('boundary_steps')} "
              f"{time.time()-t0:.0f}s", flush=True)
    print(f"CONFIG_DONE {cfg}", flush=True)

print("ALL_DONE", flush=True)
