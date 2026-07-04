// future-entropy — creative-writing sampler for llama.cpp
//
// Method (countbayesie.com 2026-07-01): for each candidate next-token w in
// the top-k of p(.|ctx), decode ONE lookahead step to get q_w = p(.|ctx,w),
// compute normalized Shannon entropy H(w) over the top-n of q_w, then score
//   s(w) ∝ p(w|ctx)^(1-t) * H(w)^t,   t = (alpha+1)/2
// and sample from s. alpha=-1 is traditional sampling, +1 pure entropy.
// Optional sine "alpha-wave" over generation steps. A min-p prefilter keeps
// entropy from selecting broken word-fragments (their futures are maximally
// uncertain).
//
// KV strategy: the accepted context lives on seq 0. Each step:
//   1. seq_cp seq 0 -> seqs 1..k
//   2. one llama_decode of the k candidate tokens at position L (seq i+1)
//   3. winner j: seq_cp its position-L cell back to seq 0, seq_rm seqs 1..k
//   4. winner's lookahead logits become next step's base distribution
// => exactly one k-wide decode per generated token.

#include "llama.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

struct fe_params {
    std::string model_path;
    std::string prompt = "Write the opening paragraph of a short story about a lighthouse keeper.";
    int   n_predict  = 300;
    int   topk       = 20;
    int   topn       = 30;
    float alpha      = 0.0f;
    float wave_amp   = 0.0f;
    float wave_period= 60.0f;
    float min_p      = 0.05f;
    float temp       = 1.0f;
    float score_temp = 1.0f;
    int   seed       = 1234;
    int   n_ctx      = 4096;
    bool  raw        = false;
};

static void usage(const char * argv0) {
    fprintf(stderr,
        "usage: %s -m model.gguf [-p prompt] [-n tokens] [--alpha A] [--wave-amp W]\n"
        "          [--wave-period P] [--topk K] [--topn N] [--min-p M] [--temp T]\n"
        "          [--score-temp T] [--seed S] [--raw]\n", argv0);
    exit(1);
}

static fe_params parse_args(int argc, char ** argv) {
    fe_params p;
    for (int i = 1; i < argc; i++) {
        auto need = [&](const char * name) -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", name); usage(argv[0]); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "-m"))            p.model_path = need("-m");
        else if (!strcmp(argv[i], "-p"))            p.prompt     = need("-p");
        else if (!strcmp(argv[i], "-n"))            p.n_predict  = atoi(need("-n"));
        else if (!strcmp(argv[i], "--alpha"))       p.alpha      = atof(need("--alpha"));
        else if (!strcmp(argv[i], "--wave-amp"))    p.wave_amp   = atof(need("--wave-amp"));
        else if (!strcmp(argv[i], "--wave-period")) p.wave_period= atof(need("--wave-period"));
        else if (!strcmp(argv[i], "--topk"))        p.topk       = atoi(need("--topk"));
        else if (!strcmp(argv[i], "--topn"))        p.topn       = atoi(need("--topn"));
        else if (!strcmp(argv[i], "--min-p"))       p.min_p      = atof(need("--min-p"));
        else if (!strcmp(argv[i], "--temp"))        p.temp       = atof(need("--temp"));
        else if (!strcmp(argv[i], "--score-temp"))  p.score_temp = atof(need("--score-temp"));
        else if (!strcmp(argv[i], "--seed"))        p.seed       = atoi(need("--seed"));
        else if (!strcmp(argv[i], "--ctx"))         p.n_ctx      = atoi(need("--ctx"));
        else if (!strcmp(argv[i], "--raw"))         p.raw        = true;
        else usage(argv[0]);
    }
    if (p.model_path.empty()) usage(argv[0]);
    return p;
}

// softmax with temperature over a full logits row, in place into `probs`
static void softmax_t(const float * logits, int n, float temp, std::vector<float> & probs) {
    probs.resize(n);
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n; i++) { probs[i] = expf((logits[i] - mx) / temp); sum += probs[i]; }
    for (int i = 0; i < n; i++) probs[i] = (float)(probs[i] / sum);
}

// normalized Shannon entropy over the renormalized top-n of softmax(logits)
static float topn_norm_entropy(const float * logits, int n_vocab, int topn) {
    std::vector<float> v(logits, logits + n_vocab);
    std::nth_element(v.begin(), v.begin() + topn, v.end(), std::greater<float>());
    float mx = *std::max_element(v.begin(), v.begin() + topn);
    double sum = 0.0;
    std::vector<double> e(topn);
    for (int i = 0; i < topn; i++) { e[i] = exp((double)(v[i] - mx)); sum += e[i]; }
    double h = 0.0;
    for (int i = 0; i < topn; i++) {
        double q = e[i] / sum;
        if (q > 1e-12) h -= q * log(q);
    }
    return (float)(h / log((double)topn));
}

int main(int argc, char ** argv) {
    fe_params par = parse_args(argc, argv);

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    llama_model * model = llama_model_load_from_file(par.model_path.c_str(), mp);
    if (!model) { fprintf(stderr, "failed to load model\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = par.n_ctx;
    cp.n_batch   = std::max(512, par.topk);
    cp.n_seq_max = par.topk + 1;
    // unified KV: seqs share one buffer with per-cell membership, so the
    // per-step full-context seq_cp forks are metadata-only and the partial
    // winner-cell copy-back is supported (split streams assert on it)
    cp.kv_unified = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    llama_memory_t mem = llama_get_memory(ctx);

    // gemma chat format unless --raw
    std::string text = par.raw ? par.prompt
        : "<start_of_turn>user\n" + par.prompt + "<end_of_turn>\n<start_of_turn>model\n";

    std::vector<llama_token> toks(text.size() + 16);
    int n_prompt = llama_tokenize(vocab, text.c_str(), (int)text.size(),
                                  toks.data(), (int)toks.size(), /*add_special*/ true, /*parse_special*/ true);
    if (n_prompt < 0) { fprintf(stderr, "tokenize failed\n"); return 1; }
    toks.resize(n_prompt);

    // prefill seq 0, logits for the last token only
    llama_batch batch = llama_batch_init(std::max((int)cp.n_batch, par.topk), 0, 1);
    for (int base = 0; base < n_prompt; base += cp.n_batch) {
        int n = std::min((int)cp.n_batch, n_prompt - base);
        batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            batch.token[i]    = toks[base + i];
            batch.pos[i]      = base + i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0]= 0;
            batch.logits[i]   = (base + i == n_prompt - 1);
        }
        if (llama_decode(ctx, batch)) { fprintf(stderr, "prefill decode failed\n"); return 1; }
    }

    std::vector<float> base_logits(llama_get_logits_ith(ctx, batch.n_tokens - 1),
                                   llama_get_logits_ith(ctx, batch.n_tokens - 1) + n_vocab);

    std::mt19937 rng(par.seed);
    const int k = par.topk;
    std::vector<float> probs, scores(k), h(k);
    std::vector<int>   cand(k);
    int L = n_prompt;

    for (int step = 0; step < par.n_predict; step++) {
        softmax_t(base_logits.data(), n_vocab, par.temp, probs);

        // top-k candidate ids by base probability
        std::vector<int> idx(n_vocab);
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                          [&](int a, int b) { return probs[a] > probs[b]; });
        std::copy(idx.begin(), idx.begin() + k, cand.begin());

        // fork the context and decode all k candidates at position L
        for (int i = 0; i < k; i++) llama_memory_seq_cp(mem, 0, 1 + i, -1, -1);
        batch.n_tokens = k;
        for (int i = 0; i < k; i++) {
            batch.token[i]    = cand[i];
            batch.pos[i]      = L;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0]= 1 + i;
            batch.logits[i]   = true;
        }
        if (llama_decode(ctx, batch)) { fprintf(stderr, "lookahead decode failed\n"); return 1; }

        // score: s = p^(1-t) * H^t with min-p prefilter; wave over alpha
        float alpha = par.alpha;
        if (par.wave_amp != 0.0f) {
            alpha += par.wave_amp * sinf(2.0f * (float)M_PI * step / par.wave_period);
            alpha = std::max(-1.0f, std::min(1.0f, alpha));
        }
        const float t = (alpha + 1.0f) / 2.0f;
        const float p_top = probs[cand[0]];
        for (int i = 0; i < k; i++) {
            h[i] = topn_norm_entropy(llama_get_logits_ith(ctx, i), n_vocab, par.topn);
            const float pi = probs[cand[i]];
            if (i > 0 && pi < par.min_p * p_top) { scores[i] = -INFINITY; continue; }
            scores[i] = ((1.0f - t) * logf(std::max(pi, 1e-12f)) +
                         t * logf(std::max(h[i], 1e-6f))) / par.score_temp;
        }
        softmax_t(scores.data(), k, 1.0f, probs);  // reuse probs as score dist
        std::discrete_distribution<int> dist(probs.begin(), probs.begin() + k);
        const int j = dist(rng);

        // winner's lookahead cell becomes part of seq 0; drop the fork seqs
        const float * wl = llama_get_logits_ith(ctx, j);
        base_logits.assign(wl, wl + n_vocab);
        llama_memory_seq_cp(mem, 1 + j, 0, L, L + 1);
        for (int i = 0; i < k; i++) llama_memory_seq_rm(mem, 1 + i, -1, -1);
        L++;

        const llama_token tok = cand[j];
        if (llama_vocab_is_eog(vocab, tok)) break;
        char buf[256];
        int n = llama_token_to_piece(vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) { fwrite(buf, 1, n, stdout); fflush(stdout); }
    }
    printf("\n");

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
