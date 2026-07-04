# future-entropy-sampler

An implementation and empirical evaluation of the **future-entropy sampler** for
creative writing, from the Count Bayesie post
["Making LLMs better at creative writing using entropy"](https://www.countbayesie.com/blog/2026/7/1/making-llms-better-at-creative-writing-using-entropy)
— plus the two findings the post doesn't tell you:

1. **The effect is genre-dependent, with the sign flipping.** Every-token entropy
   sampling was ranked *worst* of four configs by every blind judge on long-form
   narration, and *best* by every blind judge on dialogue-heavy chapters. Mechanism:
   entropy-seeking favors language that keeps futures open — in narration that means
   vague, portentous abstraction (slop); in dialogue it means deflection, withholding,
   and oblique replies (craft).
2. **Gating the lookahead to quoted dialogue keeps the wins and drops the losses.**
   `fe_mode: "quote"` (full entropy scoring only inside quoted speech, plain
   sampling in narration) beats the official `google/gemma-4-31b-it` EQ-Bench
   creative-writing entry **58.9%** head-to-head over 3 full iterations
   (**≈ +62 Elo**, 95% CI +13..+114), and beats an identical-setup baseline by
   **≈ +190 Elo** in all three iterations — with no measurable regression on
   purple prose, verbosity, or cliché criteria.

Full write-up: [`notes/FINDINGS.md`](notes/FINDINGS.md).

## The method

For each candidate next-token `w` in the top-k of `p(.|ctx)`, decode one lookahead
step to get `q_w = p(.|ctx, w)`, compute normalized Shannon entropy `Ĥ(w)` over the
top-n of `q_w`, then score:

```
s(w) ∝ p(w|ctx)^(1-t) · Ĥ(w)^t        t = (α+1)/2
```

`α = -1` is ordinary sampling; `α = +1` selects purely for open futures. A sine
"α-wave" over generation steps is also implemented.

## What's here

```
llama.cpp-example/   C++ implementation: CLI + OpenAI-compatible server
prototype/           Python/transformers prototype (batched lookahead, KV at batch=k)
eval/scripts/        Generation runners, blind-eval builders, EQ-Bench pairwise
                     harness, aggregators
eval/results/        All 576 raw pairwise verdicts (3 iterations, both presentation
                     orders), all 288 of our generations, rubric-round scores
notes/FINDINGS.md    Full experimental narrative and results
```

## Building (llama.cpp)

Drop `llama.cpp-example/` into `llama.cpp/examples/future-entropy/`, append
`add_subdirectory(future-entropy)` to `examples/CMakeLists.txt`, then:

```bash
cmake -B build -DGGML_CUDA=ON
cmake --build build --target llama-future-entropy llama-future-entropy-server
```

Run the server (`-m model.gguf --port 8100 --ctx 16384`) and call
`/v1/chat/completions` with per-request knobs:

```json
{
  "messages": [{"role": "user", "content": "Write a scene..."}],
  "alpha": 1.0, "fe_mode": "quote",
  "topk": 20, "topn": 30, "min_p": 0.05,
  "wave_amp": 0.0, "wave_period": 60, "score_temp": 1.0,
  "min_tokens": 0, "max_tokens": 2400
}
```

`fe_mode`: `"every"` (token-level, the blog's version) | `"sentence"` (lookahead at
sentence starts — tested, a wash) | `"quote"` (lookahead inside quoted dialogue only —
the recommended setting).

## Implementation notes that turn out to be load-bearing

- **KV strategy**: accepted context on seq 0 with `kv_unified = true`; per step,
  `seq_cp` fork to k sequences (metadata-only), one k-wide batched decode at position
  L, keep the winner's cell, `seq_rm` the forks. Exactly one k-wide decode per token
  (~10.7 tok/s for a 31B Q4 at k=20 on 2× RTX 3080 vs ~22 tok/s plain). Split-stream
  KV (the default) asserts on the partial-range `seq_cp`.
- **min-p prefilter (required)**: without it, high α selects broken word-fragments —
  garbage prefixes have maximally uncertain futures, and entropy loves them. With
  candidates required to hold ≥5–10% of the top token's probability, even α = 1.0 is
  fully coherent.
- **Repetition guard (missing here, add one)**: one benchmark prompt variant collapsed
  *both* the entropy config and the plain baseline into a token loop; min-p locks the
  loop in once entered. Any custom sampling loop needs a repeat-penalty window.
- **Length forcing is subtle**: masking EOS makes the model spell end-markers as text
  or drain probability into `<pad>` (compute your min-p threshold *after* masking).
  On early stop attempts, injecting a paragraph break degrades gracefully.

## Evaluation methodology (summary)

- **Blind rounds**: 4 configs, same prompt, labels shuffled; three independent LLM
  judge sessions with distinct lenses (craft / structure / freshness) plus a blind
  ChatGPT read (different model family). Long-form narration: every-token entropy
  last 4/4. Dialogue chapters: first 4/4.
- **EQ-Bench creative-writing v3 pairwise**: the
  [bench repo](https://github.com/EQ-bench/creative-writing-bench) ships its prompts,
  per-iteration seed modifiers, pairwise judge template, and every leaderboard model's
  stored generations. We generated all 32 prompts × 3 iterations with the exact seed
  variants the official gemma-4-31b-it run used (verified 32/32 per iteration; temp
  0.7, min_p 0.1 per bench convention) and judged ours vs the official piece for the
  same prompt+iteration with the bench's pairwise template verbatim, both presentation
  orders — 576 verdicts. Judge: Claude Sonnet (current); the official run was judged by
  Sonnet-4 (same family, newer version — the main apples-to-apples caveat).
- Model: `google/gemma-4-31b-it`, Q4_K_M GGUF (unsloth), llama.cpp, 2× RTX 3080 20GB.

### Headline results

| config (vs official pieces)   | iter 1 | iter 2 | iter 3 | pooled win rate | Elo delta (95% CI) |
|-------------------------------|-------:|-------:|-------:|----------------:|-------------------:|
| baseline (our Q4, plain)      |  37.5% |  28.6% |  21.9% |           32.5% |    −127 (−183..−77) |
| **quote-gated entropy α=1.0** |  60.9% |  84.4% |  28.1% |       **58.9%** | **+62 (+13..+114)** |

The baseline row is the control: our quantized/self-served stack *loses* to the
official full-precision pieces, so the sampler first pays back that handicap and then
clears the bar. The per-iteration variance on the vs-official axis is large (both
configs move together — official per-iteration piece quality varies); the
quote10-vs-baseline gap is positive in all three iterations and is the robust number.

## References

- Original method: W. Kurt, *Making LLMs better at creative writing using entropy*,
  Count Bayesie, 2026-07-01 —
  <https://www.countbayesie.com/blog/2026/7/1/making-llms-better-at-creative-writing-using-entropy>
- Reddit discussion: <https://www.reddit.com/r/LocalLLaMA/comments/1ul6enz/making_llms_better_at_creative_writing_using/>
- Benchmark: EQ-Bench Creative Writing v3 — <https://eqbench.com/creative_writing.html>,
  <https://github.com/EQ-bench/creative-writing-bench> (prompts, judge templates, and
  stored leaderboard generations are from this repo and are not redistributed here)
- Engine: llama.cpp — <https://github.com/ggml-org/llama.cpp>
- Model: <https://huggingface.co/google/gemma-4-31b-it> (Q4_K_M GGUF via
  <https://huggingface.co/unsloth/gemma-4-31B-it-GGUF>)

## License

MIT — see [LICENSE](LICENSE). The generated fiction in `eval/results/generations/`
is machine output provided for reproducibility.
