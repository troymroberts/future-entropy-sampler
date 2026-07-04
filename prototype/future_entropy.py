#!/usr/bin/env python3
"""Future-entropy sampler prototype.

Method (countbayesie.com, 2026-07-01, "Making LLMs better at creative
writing using entropy"):

  For each candidate next-token w drawn from the top-k of p(.|ctx):
    1. look ahead one step:  q_w = p(. | ctx, w)
    2. normalized Shannon entropy H_hat(w) over the top-n of q_w
    3. score  s(w) proportional to p(w|ctx)^(1-t) * H_hat(w)^t,
       where t = (alpha+1)/2 crossfades between pure-probability
       (alpha=-1, traditional sampling) and pure-future-entropy (alpha=+1).
       alpha=0 is the balanced s(w) = sqrt(p * H) regime.
    4. sample the next token from the normalized scores.
  Optional "alpha-wave": alpha oscillates on a sine over generation steps
  so the text alternates between exploratory and consolidating phases.

Implementation notes:
  The lookahead requires evaluating the model one step past every
  candidate. We keep the KV cache at batch=k with the context replicated
  across all k rows. Each generation step is ONE batched forward:
    - feed the k candidate tokens (k, 1) -> logits (k, V) are exactly the
      k future distributions q_w needed for scoring
    - after picking winner row j, overwrite the newest cache position in
      every row with row j's keys/values, so all rows again share an
      identical context including the chosen token
    - row j's logits are simultaneously next step's base distribution
  Cost: ~k-wide batch per token instead of 1, no extra sequential passes.
"""

import argparse
import math
import sys

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer


def cache_layers(cache):
    """Return per-layer (keys, values) tensor pairs across transformers versions."""
    if hasattr(cache, "layers"):  # transformers >= 5
        return [(l.keys, l.values) for l in cache.layers if l.keys is not None]
    return list(zip(cache.key_cache, cache.value_cache))  # transformers 4.x


def broadcast_winner_kv(cache, j):
    """Make every batch row's newest KV position identical to winner row j."""
    for keys, values in cache_layers(cache):
        keys[:, :, -1, :] = keys[j : j + 1, :, -1, :]
        values[:, :, -1, :] = values[j : j + 1, :, -1, :]


def normalized_topn_entropy(logits, n):
    """H over the renormalized top-n of softmax(logits), scaled to [0, 1].

    logits: (k, V) -> returns (k,)
    """
    top = logits.topk(n, dim=-1).values
    p = F.softmax(top, dim=-1)  # renormalized over the top-n
    h = -(p * torch.log(p.clamp_min(1e-12))).sum(-1)
    return h / math.log(n)


def alpha_at(step, args):
    if args.wave_amp == 0.0:
        return args.alpha
    a = args.alpha + args.wave_amp * math.sin(2 * math.pi * step / args.wave_period)
    return max(-1.0, min(1.0, a))


@torch.inference_mode()
def generate_future_entropy(model, tok, prompt_ids, args):
    k, n = args.topk, args.topn
    batch = prompt_ids.expand(k, -1).contiguous()

    out = model(input_ids=batch, use_cache=True)
    cache = out.past_key_values
    base_logits = out.logits[0, -1]  # rows are identical; take row 0

    generated = []
    alphas = []
    for step in range(args.max_new_tokens):
        scaled = base_logits / args.temperature
        base_probs = F.softmax(scaled, dim=-1)
        cand_probs, cand_ids = base_probs.topk(k)
        # min-p prefilter: entropy may only rerank plausible tokens, otherwise
        # high alpha favors broken word-fragments (their futures are maximally
        # uncertain). Keep the batch at k by masking scores of filtered lanes.
        viable = cand_probs >= args.min_p * cand_probs[0]
        viable[0] = True

        # one batched forward past all k candidates
        out = model(input_ids=cand_ids.view(k, 1), use_cache=True, past_key_values=cache)
        cache = out.past_key_values
        future_logits = out.logits[:, -1, :]  # (k, V) = q_w for each candidate
        h_hat = normalized_topn_entropy(future_logits, n)  # (k,)

        alpha = alpha_at(step, args)
        t = (alpha + 1.0) / 2.0
        log_s = (1.0 - t) * torch.log(cand_probs.clamp_min(1e-12)) + t * torch.log(
            h_hat.clamp_min(1e-6)
        )
        log_s = log_s.masked_fill(~viable, float("-inf"))
        s = F.softmax(log_s / args.score_temperature, dim=-1)

        j = torch.multinomial(s, 1).item()
        token = cand_ids[j].item()

        broadcast_winner_kv(cache, j)
        base_logits = future_logits[j]

        generated.append(token)
        alphas.append(alpha)
        if token == tok.eos_token_id or token in args.extra_eos:
            break

    return generated, alphas


@torch.inference_mode()
def generate_baseline(model, tok, prompt_ids, args, greedy):
    ids = prompt_ids.clone()
    out = model(input_ids=ids, use_cache=True)
    cache, logits = out.past_key_values, out.logits[0, -1]
    generated = []
    for _ in range(args.max_new_tokens):
        if greedy:
            token = logits.argmax().item()
        else:
            probs = F.softmax(logits / args.temperature, dim=-1)
            token = torch.multinomial(probs, 1).item()
        generated.append(token)
        if token == tok.eos_token_id or token in args.extra_eos:
            break
        out = model(
            input_ids=torch.tensor([[token]], device=ids.device),
            use_cache=True,
            past_key_values=cache,
        )
        cache, logits = out.past_key_values, out.logits[0, -1]
    return generated


def distinct_n(tokens, n):
    if len(tokens) < n:
        return 0.0
    grams = [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]
    return len(set(grams)) / len(grams)


SWEEP_PROMPTS = {
    "lighthouse": "Write the opening paragraph of a short story about a lighthouse keeper.",
    "dishwasher": "Write a 200-word story that begins: 'The dishwasher had opinions.'",
}

# (name, overrides) — kind greedy/temp/fe. The sweep maps the *shape* of the
# alpha response on this model; exact operating points are model-specific.
SWEEP_SETTINGS = [
    ("greedy", {"kind": "greedy"}),
    ("temp10", {"kind": "temp"}),
    ("fe_a-05", {"kind": "fe", "alpha": -0.5}),
    ("fe_a00", {"kind": "fe", "alpha": 0.0}),
    ("fe_a03", {"kind": "fe", "alpha": 0.3}),
    ("fe_a06", {"kind": "fe", "alpha": 0.6}),
    ("fe_a10", {"kind": "fe", "alpha": 1.0}),
    ("fe_wav_c02_a06_p50", {"kind": "fe", "alpha": 0.2, "wave_amp": 0.6, "wave_period": 50.0}),
    ("fe_wav_c00_a10_p80", {"kind": "fe", "alpha": 0.0, "wave_amp": 1.0, "wave_period": 80.0}),
]


def run_sweep(model, tok, args):
    import os

    os.makedirs(args.out_dir, exist_ok=True)
    print(f"{'prompt':<12} {'setting':<22} {'toks':>5} {'d2':>6} {'d3':>6}")
    for pname, ptext in SWEEP_PROMPTS.items():
        ids = tok.apply_chat_template(
            [{"role": "user", "content": ptext}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
        if not torch.is_tensor(ids):
            ids = ids["input_ids"]
        ids = ids.to(model.device)
        for sname, over in SWEEP_SETTINGS:
            a = argparse.Namespace(**vars(args))
            for key, val in over.items():
                setattr(a, key, val)
            torch.manual_seed(a.seed)
            if over["kind"] == "greedy":
                toks = generate_baseline(model, tok, ids, a, greedy=True)
            elif over["kind"] == "temp":
                toks = generate_baseline(model, tok, ids, a, greedy=False)
            else:
                toks, _ = generate_future_entropy(model, tok, ids, a)
            text = tok.decode(toks, skip_special_tokens=True)
            with open(f"{args.out_dir}/{pname}_{sname}.txt", "w") as f:
                f.write(f"[{pname} / {sname} / {over}]\n\n{text}\n")
            print(
                f"{pname:<12} {sname:<22} {len(toks):>5} "
                f"{distinct_n(toks, 2):>6.3f} {distinct_n(toks, 3):>6.3f}"
            )
            sys.stdout.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="unsloth/gemma-3n-E2B-it")
    ap.add_argument("--prompt", default="Write the opening paragraph of a short story about a lighthouse keeper.")
    ap.add_argument("--mode", choices=["greedy", "temp", "fe", "compare", "sweep"], default="compare")
    ap.add_argument("--out-dir", default="/work/out/sweep")
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--topk", type=int, default=20, help="candidate tokens per step (lookahead batch width)")
    ap.add_argument("--topn", type=int, default=30, help="top-n of the future distribution used for entropy")
    ap.add_argument("--alpha", type=float, default=0.0, help="-1=pure probability, 0=balanced, +1=pure future entropy")
    ap.add_argument("--wave-amp", type=float, default=0.0, help="alpha-wave amplitude (0 disables)")
    ap.add_argument("--wave-period", type=float, default=60.0, help="alpha-wave period in tokens")
    ap.add_argument("--score-temperature", type=float, default=1.0, help="temperature applied to the blended score")
    ap.add_argument("--min-p", type=float, default=0.05, help="candidate must have p >= min_p * p_max to be sampleable")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--raw-prompt", action="store_true", help="skip the chat template")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, torch_dtype=torch.bfloat16, device_map="cuda:0"
    )
    model.eval()

    # gemma family ends turns with <end_of_turn>, not eos
    args.extra_eos = set()
    eot = tok.convert_tokens_to_ids("<end_of_turn>")
    if eot is not None and eot >= 0:
        args.extra_eos.add(eot)

    if args.raw_prompt:
        prompt_ids = tok(args.prompt, return_tensors="pt").input_ids
    else:
        prompt_ids = tok.apply_chat_template(
            [{"role": "user", "content": args.prompt}],
            add_generation_prompt=True,
            return_tensors="pt",
        )
    if not torch.is_tensor(prompt_ids):  # transformers 5 returns BatchEncoding
        prompt_ids = prompt_ids["input_ids"]
    prompt_ids = prompt_ids.to(model.device)

    def run(mode):
        torch.manual_seed(args.seed)
        if mode == "greedy":
            toks = generate_baseline(model, tok, prompt_ids, args, greedy=True)
        elif mode == "temp":
            toks = generate_baseline(model, tok, prompt_ids, args, greedy=False)
        else:
            toks, alphas = generate_future_entropy(model, tok, prompt_ids, args)
        text = tok.decode(toks, skip_special_tokens=True)
        print(f"\n{'=' * 20} {mode} {'=' * 20}")
        if mode == "fe":
            wave = f", wave amp={args.wave_amp} period={args.wave_period}" if args.wave_amp else ""
            print(f"[alpha={args.alpha}{wave}, topk={args.topk}, topn={args.topn}, T={args.temperature}]")
        print(text)
        sys.stdout.flush()

    if args.mode == "sweep":
        run_sweep(model, tok, args)
    elif args.mode == "compare":
        for m in ("greedy", "temp", "fe"):
            run(m)
    else:
        run(args.mode)


if __name__ == "__main__":
    main()
