Follow-up: implementation + benchmark results

  # We implemented the future-entropy sampler and ran it against EQ-Bench. It works — but only where you point it.

  A weekend of blind evals and 576 pairwise judgments later: the method as published hurts narration, meaningfully improves dialogue, and a dialogue-gated variant lifts Gemma-4-31B ~+60 Elo on the EQ-Bench creative-writing protocol — with zero measurable purple-prose cost.

  
    **TL;DR.** We implemented the [future-entropy sampler](https://www.countbayesie.com/blog/2026/7/1/making-llms-better-at-creative-writing-using-entropy) in llama.cpp and blind-tested it hard. Token-level entropy sampling (the blog's version) was ranked *worst* of 4 configs by every blind judge on long-form narration and *best* by every blind judge on dialogue-heavy chapters — the effect is genre-dependent, with a clean mechanistic explanation. Gating the entropy lookahead to fire *only inside quoted dialogue* keeps the wins and drops the losses: on EQ-Bench creative-writing v3 (pairwise protocol, 3 full iterations, 576 position-swapped judgments) it beats the official gemma-4-31b-it pieces 58.9% of the time (≈ +62 Elo, 95% CI +13..+114) and beats an identical-setup baseline by ≈ +190 Elo in all three iterations. Per-criterion: better character authenticity, originality and coherence; *no* regression on purple prose, verbosity or clichés.

  

  
## The method, briefly

  For each candidate next-token *w*, run the model one step ahead to get the distribution after appending *w*, compute normalized Shannon entropy over its top-n, and score `s(w) ∝ p(w|ctx)^(1−t) · Ĥ(w)^t` where `t = (α+1)/2`. α = −1 is ordinary sampling, α = +1 is pure "choose the token that keeps the most futures open." The blog also proposes a sine "α-wave" so the text oscillates between exploration and consolidation.

  
## Implementation

  llama.cpp, standalone example + an OpenAI-compatible server. The trick that makes it cheap: keep the accepted context on sequence 0 with a *unified* KV cache, fork it to k sequences per step with `seq_cp` (metadata-only), decode all k candidates in one batch at position L, keep the winner's cell, drop the forks. Exactly one k-wide decode per generated token — with k=20 on a 31B Q4 across two RTX 3080s we get ~10.7 tok/s vs ~22 for plain decoding. Two implementation notes that matter:

  
    - **A min-p prefilter is load-bearing.** Naive high-α selects broken word-fragments, because a mangled prefix has a maximally uncertain future — entropy *loves* garbage. Requiring candidates to hold ≥5–10% of the top token's probability before entropy may rerank them makes even α = 1.0 fully coherent.

    - **Split-stream KV asserts on partial-range `seq_cp`** — you need `kv_unified = true`, which is also what makes the per-step forks free.

  

  
## Round 1: it really does change the writing

  Model: Gemma-4-31B-it (Q4_K_M). On short pieces, α = 1.0 output is visibly less template-bound than greedy/temperature sampling — it escapes stock character names and stock arcs, distinct-2 climbs from ~0.91 to ~0.97, and side-by-side the entropy pieces read "fresher." So far, exactly what the blog promises.

  
## Round 2: long-form narration — unanimous last place

  Four ~2,100-word stories from one prompt/seed: plain baseline, every-token α = 1.0, a *uniform-over-viable-candidates* null (diversity without the lookahead — the "does the lookahead earn its 20× compute" control), and an α-wave. Blind-shuffled, judged by three independent LLM judges with different lenses (craft / structure / freshness) plus a blind ChatGPT read from a different model family. Result: **every-token entropy ranked last, 4/4 judges**; the no-lookahead uniform null tied the baseline for first.

  The failure has a mechanism: *entropy-seeking systematically prefers vague, portentous language, because abstraction keeps more futures open than concrete commitment does.* "The heat was a physical weight" can go anywhere next; "the ink turned to sticky syrup" narrows the future. Over 2,600 tokens that bias compounds into exactly the inflated AI-slop register the method was meant to escape. All four judges independently described the entropy piece as the most over-written.

  
## Round 3: dialogue-heavy chapters — unanimous first place

  Same protocol, but a chapter carried almost entirely by charged dialogue (estranged siblings dividing a house), ~3,500–4,500 words, independent seeds per arm. Total reversal: **every-token α = 1.0 ranked first, 4/4 blind judges** (three lenses + ChatGPT again), with all four independently calling it the only distinguishable piece — "drier, more withheld, closes on objects rather than statements." Same sampler, same α, same model.

  Why the sign flips: dialogue is made of short concrete lines, so vagueness has nowhere to live — and "keep futures open" turns into *conversational* openness: deflection, withholding, answering a different question. Those are precisely the moves that read as good dialogue craft.

  
## The variant: quote-gated entropy

  So we gated it: full future-entropy lookahead *only while inside quoted speech* (straight + curly quote state tracking, newline reset), plain temperature+min-p sampling in narration. Side benefit: most tokens skip the k-wide fork, so it runs ~2× faster than every-token mode. (We also tried gating at sentence boundaries — statistically a wash; the win comes from entropy pressure *throughout* speech, not at structural branch points.)

  
## Benchmark: EQ-Bench creative writing v3, replicated locally

  The [bench repo](https://github.com/EQ-bench/creative-writing-bench) ships everything needed to reproduce its pairwise protocol without touching the leaderboard: the 32 prompts with per-iteration seed modifiers, the judging/pairwise prompt templates, and — crucially — the *stored generated pieces* of every leaderboard model, including `google/gemma-4-31b-it` (official leaderboard score: 1384.6 normalized Elo). Our protocol:

  
    - Generate all 32 prompts × 3 iterations with the exact per-iteration seed modifiers the official run used (verified 32/32 per iteration), at the bench's sampling convention (temp 0.7, min_p 0.1), for two configs: identical-setup **baseline** and **quote-gated α = 1.0**.

    - Pairwise-judge each of our pieces against the official piece for the same prompt and iteration, using the bench's pairwise template verbatim (anonymized writer IDs, forced per-criterion winners with +/++/+++ margins), **both presentation orders** to cancel position bias. 576 verdicts total.

    - Judge: Claude Sonnet (current). The official run was judged by Sonnet-4 — same family, newer version. That's the main apples-to-apples caveat; pairwise judging is far more robust to judge drift than absolute rubric scores, which is why we used it.

  

  
| config (vs official pieces) | iter 1 | iter 2 | iter 3 | pooled n | win rate | Elo delta (95% CI) |
|---|---|---|---|---|---|---|
| baseline (our Q4, plain sampling) | 37.5% | 28.6% | 21.9% | 191 | 32.5% | -127 (-183..-77) |
| **quote-gated entropy a=1.0** | 60.9% | 84.4% | 28.1% | 192 | **58.9%** | **+62 (+13..+114)** |

  How to read that honestly:

  
    - **The baseline row is the control that gives the headline meaning.** Our plain-sampled Q4_K_M quant *loses* to the official (full-precision, API-served) pieces at 32.5% — that's the quant/setup handicap. The sampler first pays that back and then clears the official bar: net sampler effect ≈ +190 Elo against the identical-setup baseline, and it beat baseline in **all three iterations** (+23 / +56 / +6 win-rate points).

    - **The vs-official axis is volatile per iteration** — both configs crashed together in iteration 3 and soared/sank together elsewhere, i.e. the official run's per-iteration piece quality (and seed-variant difficulty) swings a lot. The pooled +62 (CI excluding zero) is the defensible number; the ~1447 leaderboard-equivalent placement is indicative, not an official entry.

    - **Per-criterion breakdown, pooled:** the gains concentrate exactly where an entropy sampler should earn them — character authenticity (67% win rate on that criterion in iteration 1), interesting/original, coherence — while the three slop-guard criteria (avoids clichés / flowery verbosity / poetic overload) stay at or above parity. We also ran the bench's absolute 0–20 rubric with a stronger judge (Opus): dead heat between all our configs (13.95 vs 13.96) — and the same judge scores the official pieces 13.64, versus their published 16.02 under Sonnet-4. Absolute rubric scores compress and don't cross judges; pairwise is the instrument that resolves. (This matches why the bench itself made pairwise Elo the leaderboard metric.)

  

  
## Failure modes we hit (so you don't have to)

  
    - **Fragment attraction:** without min-p, high α picks broken word-fragments (max-entropy futures). Fix: min-p prefilter before entropy reranks.

    - **Vagueness drift:** in narration, entropy prefers abstraction — the unanimous long-form loss above. Fix: gate to dialogue (or don't use it for narration).

    - **Repetition attractor:** one bench prompt variant collapsed *both* configs (including plain baseline) into an "own own own…" loop — a model×prompt attractor that min-p locks in. A repeat-penalty window is a required guardrail for any custom sampling loop; stock stacks get this for free.

    - **End-token masking is subtle:** if you force min-length by masking EOS, the model spells end-markers as text or drains probability into `<pad>`. Injecting a paragraph break on early stop attempts degrades gracefully.

  

  
## A note on "I don't post code any more — it doesn't make sense in an agentic world"

  OP said this downthread, and having just spent a day doing exactly what he recommends — pointing an agent at the post and building our own copy — I want to push back on it, because this project is probably the strongest available test of the claim and it cuts the other way.

  Yes, the agentic replication worked: prose-only description to working llama.cpp implementation in an afternoon. But here's the thing — **almost everything that determines whether this sampler helps or hurts is a detail the post doesn't specify.** Without a min-p prefilter (not in the post), α > ~0.4 degenerates into word-fragment garbage. Without repetition handling (not in the post), custom sampling loops hit collapse attractors. Applied to narration (the post's own demo domain!) it loses blind evals unanimously; the entire benefit lives in a gating decision the post never had to confront. Two people who "build their own version" will get *different samplers with different signs of effect* and argue past each other — which is precisely the unfalsifiable situation the first commenter was complaining about.

  And the part of this write-up with actual numbers in it exists *only because someone else rejected that philosophy*: EQ-Bench ships its prompts, judge templates, and every leaderboard model's raw generations. That's what let us anchor our results to the official gemma-4-31b-it entry instead of vibes. Reference implementations aren't about saving the reader typing — they pin down the load-bearing details, make results comparable across replicas, and let failures be diagnosed instead of disputed. Agents make code cheaper to *write*; they make shared, pinned-down artifacts *more* valuable, not less, because now there are a hundred divergent replicas instead of three. "The code is the least important part" is true right up until two experiments disagree.

  
## Bottom line for the blog's method

  The core insight — score candidates by the openness of their futures — is real and cheap enough to run locally. But applied uniformly it's a genre roulette: it makes narration worse in the precise way it makes dialogue better. Treat α not as a global knob but as a *discourse-context* knob. Our quote-gating is the crudest possible version of that and it already clears a leaderboard model; smarter gating (semantic entropy over clustered futures, concreteness-corrected entropy, closed-loop entropy targeting) is the obvious next rung.

  Setup: Gemma-4-31B-it Q4_K_M on 2× RTX 3080 20GB via llama.cpp (custom sampler + OpenAI-compatible server, ~600 LOC); blind evals via independent LLM judge sessions with per-prompt shuffled labels and position-swapped pairwise duplicates; EQ-Bench materials from the public repo. Happy to share the patch, scripts, and all 576 raw verdicts.
