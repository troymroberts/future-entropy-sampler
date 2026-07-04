// future-entropy-server — minimal OpenAI-compatible server exposing the
// future-entropy sampler (see future-entropy.cpp for the method).
//
// Deliberately NOT integrated into llama-server: its sampler abstraction is
// a pure function of current logits, while this sampler needs k extra
// decodes per emitted token. Single slot, requests serialized by mutex —
// this is an experiment server, not a production one.
//
// POST /v1/chat/completions
//   { "messages": [...], "max_tokens": 300,
//     "temperature": 1.0, "alpha": 0.0, "wave_amp": 0.0, "wave_period": 60,
//     "topk": 20, "topn": 30, "min_p": 0.05, "score_temp": 1.0, "seed": -1 }
// alpha=-1 with wave_amp=0 is traditional temperature sampling (still paying
// the lookahead cost). Non-streaming only for now.
// Also: GET /health, GET /v1/models.

#include "llama.h"

#include "../../vendor/cpp-httplib/httplib.h"
#include "../../vendor/nlohmann/json.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <numeric>
#include <random>
#include <regex>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static const int MAX_TOPK = 64;

struct gen_params {
    int   max_tokens = 300;
    int   min_tokens = 0;    // mask end-of-generation tokens until this many emitted
    int   topk       = 20;
    int   topn       = 30;
    float alpha      = 0.0f;
    float wave_amp   = 0.0f;
    float wave_period= 60.0f;
    float min_p      = 0.05f;
    float temp       = 1.0f;
    float score_temp = 1.0f;
    long  seed       = -1;   // -1: random per request
    std::string fe_mode = "every";  // "every" | "sentence" (lookahead at sentence
                                    // starts) | "quote" (lookahead inside quoted
                                    // dialogue only — narration gets plain sampling)
};

// true if the emitted text currently ends a sentence (or line): terminator
// punctuation optionally followed by closing quotes/markup and whitespace
static bool ends_sentence(const std::string & s) {
    int i = (int) s.size();
    auto tail3 = [&](const char * seq) {
        return i >= 3 && memcmp(s.data() + i - 3, seq, 3) == 0;
    };
    while (i > 0 && (s[i-1] == ' ' || s[i-1] == '\t' || s[i-1] == '\r')) i--;
    if (i == 0) return false;
    if (s[i-1] == '\n') return true;
    bool stripped = true;
    while (stripped && i > 0) {
        stripped = false;
        char c = s[i-1];
        if (c == '"' || c == '\'' || c == ')' || c == '*' || c == '_') { i--; stripped = true; continue; }
        if (tail3("\xE2\x80\x9D") || tail3("\xE2\x80\x99")) { i -= 3; stripped = true; }
    }
    if (i == 0) return false;
    char c = s[i-1];
    return c == '.' || c == '!' || c == '?' || tail3("\xE2\x80\xA6");
}

static void softmax_t(const float * logits, int n, float temp, std::vector<float> & probs) {
    probs.resize(n);
    float mx = -INFINITY;
    for (int i = 0; i < n; i++) mx = std::max(mx, logits[i]);
    double sum = 0.0;
    for (int i = 0; i < n; i++) { probs[i] = expf((logits[i] - mx) / temp); sum += probs[i]; }
    for (int i = 0; i < n; i++) probs[i] = (float)(probs[i] / sum);
}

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

struct server_state {
    llama_model *   model = nullptr;
    llama_context * ctx   = nullptr;
    const llama_vocab * vocab = nullptr;
    llama_memory_t  mem = nullptr;
    llama_batch     batch;
    int             n_vocab = 0;
    uint32_t        n_batch = 512;
    std::string     model_name;
    std::vector<char> eog;    // per-token end-of-generation flag
    std::vector<char> banned; // non-EOG control tokens, never sampleable
    std::vector<llama_token> para_tokens; // "\n\n" — injected on early EOG attempts
    std::mutex      lock;
};

struct gen_result {
    std::string text;
    int prompt_tokens = 0;
    int completion_tokens = 0;
    int boundary_steps = 0;  // steps that used the k-wide entropy lookahead
    std::string finish_reason = "length";
    std::string error;
};

static gen_result generate(server_state & st, const std::string & prompt_text, const gen_params & gp) {
    gen_result res;
    const int k = std::min(std::max(gp.topk, 2), MAX_TOPK);

    llama_memory_clear(st.mem, true);

    std::vector<llama_token> toks(prompt_text.size() + 16);
    int n_prompt = llama_tokenize(st.vocab, prompt_text.c_str(), (int)prompt_text.size(),
                                  toks.data(), (int)toks.size(), true, true);
    if (n_prompt < 0) { res.error = "tokenization failed"; return res; }
    toks.resize(n_prompt);
    res.prompt_tokens = n_prompt;

    const int n_ctx = (int)llama_n_ctx(st.ctx);
    if (n_prompt + gp.max_tokens + 1 >= n_ctx) { res.error = "prompt + max_tokens exceeds context"; return res; }

    for (int base = 0; base < n_prompt; base += (int)st.n_batch) {
        int n = std::min((int)st.n_batch, n_prompt - base);
        st.batch.n_tokens = n;
        for (int i = 0; i < n; i++) {
            st.batch.token[i]    = toks[base + i];
            st.batch.pos[i]      = base + i;
            st.batch.n_seq_id[i] = 1;
            st.batch.seq_id[i][0]= 0;
            st.batch.logits[i]   = (base + i == n_prompt - 1);
        }
        if (llama_decode(st.ctx, st.batch)) { res.error = "prefill decode failed"; return res; }
    }
    std::vector<float> base_logits(llama_get_logits_ith(st.ctx, st.batch.n_tokens - 1),
                                   llama_get_logits_ith(st.ctx, st.batch.n_tokens - 1) + st.n_vocab);

    std::mt19937 rng(gp.seed >= 0 ? (unsigned)gp.seed : std::random_device{}());
    std::vector<float> probs, scores(k), h(k);
    std::vector<int>   cand(k), idx(st.n_vocab);
    int L = n_prompt;
    int n_injected = 0;
    bool last_was_inject = false;
    bool in_quote = false;  // inside quoted speech; newline resets (unbalanced-quote safety)

    for (int step = 0; step < gp.max_tokens; step++) {
        float alpha = gp.alpha;
        if (gp.wave_amp != 0.0f) {
            alpha += gp.wave_amp * sinf(2.0f * (float)M_PI * step / gp.wave_period);
            alpha = std::max(-1.0f, std::min(1.0f, alpha));
        }
        bool use_fe;
        if      (gp.fe_mode == "sentence") use_fe = step == 0 || ends_sentence(res.text);
        else if (gp.fe_mode == "quote")    use_fe = in_quote;
        else                               use_fe = true;
        const bool lookahead   = use_fe && alpha > -0.999f;  // alpha=-1 never needs it
        const bool block_eog   = res.completion_tokens < gp.min_tokens;
        llama_token tok;

        // shared base distribution for this step
        softmax_t(base_logits.data(), st.n_vocab, gp.temp, probs);

        // early-EOG handling: hard masking alone makes the model SPELL the
        // end markers with ordinary tokens ("<end_of_turn>" as text). When it
        // attempts to end before the floor, inject a paragraph break instead —
        // the context flips from "turn over" to "new paragraph", where prose
        // is the natural continuation. Never twice in a row, capped.
        if (block_eog) {
            const int amax = (int)(std::max_element(probs.begin(), probs.end()) - probs.begin());
            if (st.eog[amax] && !last_was_inject && n_injected < 16) {
                const int ni = (int)st.para_tokens.size();
                st.batch.n_tokens = ni;
                for (int i = 0; i < ni; i++) {
                    st.batch.token[i]    = st.para_tokens[i];
                    st.batch.pos[i]      = L + i;
                    st.batch.n_seq_id[i] = 1;
                    st.batch.seq_id[i][0]= 0;
                    st.batch.logits[i]   = (i == ni - 1);
                }
                if (llama_decode(st.ctx, st.batch)) { res.error = "inject decode failed"; return res; }
                const float * nl = llama_get_logits_ith(st.ctx, ni - 1);
                base_logits.assign(nl, nl + st.n_vocab);
                L += ni;
                res.text += "\n\n";
                res.completion_tokens += ni;
                n_injected++;
                last_was_inject = true;
                continue;
            }
        }
        last_was_inject = false;

        if (!lookahead) {
            // plain temperature + min-p sampling, one-token decode to advance.
            // mask EOG BEFORE computing pmax: otherwise, when the model is
            // certain it wants to end, the min-p threshold anchors on the
            // masked EOG prob, zeroes every real token, and the argmax
            // fallback lands on token 0 (<pad>) — pad-spiral until max_tokens
            for (int v = 0; v < st.n_vocab; v++)
                if (st.banned[v] || (block_eog && st.eog[v])) probs[v] = 0.0f;
            const float pmax = *std::max_element(probs.begin(), probs.end());
            double sum = 0.0;
            for (int v = 0; v < st.n_vocab; v++) {
                if (probs[v] < gp.min_p * pmax) probs[v] = 0.0f;
                sum += probs[v];
            }
            int pick = -1;
            if (sum > 0.0) {
                double r = std::uniform_real_distribution<double>(0.0, sum)(rng), acc = 0.0;
                for (int v = 0; v < st.n_vocab; v++) {
                    acc += probs[v];
                    if (probs[v] > 0.0f && acc >= r) { pick = v; break; }
                }
            }
            if (pick < 0)
                pick = (int)(std::max_element(probs.begin(), probs.end()) - probs.begin());
            tok = pick;

            st.batch.n_tokens = 1;
            st.batch.token[0]    = tok;
            st.batch.pos[0]      = L;
            st.batch.n_seq_id[0] = 1;
            st.batch.seq_id[0][0]= 0;
            st.batch.logits[0]   = true;
            if (llama_decode(st.ctx, st.batch)) { res.error = "decode failed"; return res; }
            const float * nl = llama_get_logits_ith(st.ctx, 0);
            base_logits.assign(nl, nl + st.n_vocab);
            L++;
        } else {
            res.boundary_steps++;
            // mask before top-k so p_top anchors on a real candidate
            for (int v = 0; v < st.n_vocab; v++)
                if (st.banned[v] || (block_eog && st.eog[v])) probs[v] = 0.0f;
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                              [&](int a, int b) { return probs[a] > probs[b]; });
            std::copy(idx.begin(), idx.begin() + k, cand.begin());

            for (int i = 0; i < k; i++) llama_memory_seq_cp(st.mem, 0, 1 + i, -1, -1);
            st.batch.n_tokens = k;
            for (int i = 0; i < k; i++) {
                st.batch.token[i]    = cand[i];
                st.batch.pos[i]      = L;
                st.batch.n_seq_id[i] = 1;
                st.batch.seq_id[i][0]= 1 + i;
                st.batch.logits[i]   = true;
            }
            if (llama_decode(st.ctx, st.batch)) { res.error = "lookahead decode failed"; return res; }

            const float t = (alpha + 1.0f) / 2.0f;
            const float p_top = probs[cand[0]];
            int n_viable = 0;
            for (int i = 0; i < k; i++) {
                h[i] = topn_norm_entropy(llama_get_logits_ith(st.ctx, i), st.n_vocab, gp.topn);
                const float pi = probs[cand[i]];
                if ((i > 0 && pi < gp.min_p * p_top) || (block_eog && st.eog[cand[i]])) {
                    scores[i] = -INFINITY;
                    continue;
                }
                scores[i] = ((1.0f - t) * logf(std::max(pi, 1e-12f)) +
                             t * logf(std::max(h[i], 1e-6f))) / gp.score_temp;
                n_viable++;
            }
            if (n_viable == 0) {  // e.g. top-1 is EOG under min_tokens and rest min-p'd
                for (int i = 0; i < k; i++)
                    if (!(block_eog && st.eog[cand[i]])) {
                        scores[i] = logf(std::max(probs[cand[i]], 1e-12f));
                        n_viable++;
                    }
            }
            int j = 0;
            if (n_viable > 0) {
                std::vector<float> sdist;
                softmax_t(scores.data(), k, 1.0f, sdist);
                j = std::discrete_distribution<int>(sdist.begin(), sdist.end())(rng);
            }

            const float * wl = llama_get_logits_ith(st.ctx, j);
            base_logits.assign(wl, wl + st.n_vocab);
            llama_memory_seq_cp(st.mem, 1 + j, 0, L, L + 1);
            for (int i = 0; i < k; i++) llama_memory_seq_rm(st.mem, 1 + i, -1, -1);
            L++;
            tok = cand[j];
        }

        res.completion_tokens++;
        if (llama_vocab_is_eog(st.vocab, tok)) { res.finish_reason = "stop"; break; }
        char buf[256];
        int n = llama_token_to_piece(st.vocab, tok, buf, sizeof(buf), 0, true);
        if (n > 0) {
            res.text.append(buf, n);
            for (int i = 0; i < n; i++) {  // straight-quote toggle, curly open/close, newline reset
                const unsigned char c = buf[i];
                if (c == '"') in_quote = !in_quote;
                else if (c == '\n') in_quote = false;
                else if (c == 0x9C && i >= 2 && (unsigned char)buf[i-1] == 0x80 && (unsigned char)buf[i-2] == 0xE2) in_quote = true;   // U+201C
                else if (c == 0x9D && i >= 2 && (unsigned char)buf[i-1] == 0x80 && (unsigned char)buf[i-2] == 0xE2) in_quote = false;  // U+201D
            }
        }
    }
    // gemma 4 emits reasoning-channel markers into the raw stream; strip them
    // (prod vLLM does the same via its gemma4 reasoning parser)
    static const std::regex channel_re(R"(<\|channel>\w*\n?|<channel\|>\n?)");
    res.text = std::regex_replace(res.text, channel_re, "");
    return res;
}

// gemma has no system role: fold system content into the first user turn
static std::string build_gemma_prompt(const json & messages) {
    std::string sys, out;
    for (const auto & m : messages) {
        const std::string role = m.value("role", "user");
        const std::string content = m.value("content", "");
        if (role == "system") { sys += content; continue; }
        if (role == "user") {
            out += "<start_of_turn>user\n";
            if (!sys.empty()) { out += sys + "\n\n"; sys.clear(); }
            out += content + "<end_of_turn>\n";
        } else {
            out += "<start_of_turn>model\n" + content + "<end_of_turn>\n";
        }
    }
    out += "<start_of_turn>model\n";
    return out;
}

int main(int argc, char ** argv) {
    std::string model_path, host = "0.0.0.0";
    int port = 8100, n_ctx = 8192;
    for (int i = 1; i < argc; i++) {
        auto need = [&]() -> const char * {
            if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", argv[i]); exit(1); }
            return argv[++i];
        };
        if      (!strcmp(argv[i], "-m"))     model_path = need();
        else if (!strcmp(argv[i], "--host")) host = need();
        else if (!strcmp(argv[i], "--port")) port = atoi(need());
        else if (!strcmp(argv[i], "--ctx"))  n_ctx = atoi(need());
        else { fprintf(stderr, "usage: %s -m model.gguf [--host H] [--port P] [--ctx N]\n", argv[0]); return 1; }
    }
    if (model_path.empty()) { fprintf(stderr, "-m is required\n"); return 1; }

    llama_backend_init();
    server_state st;

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    st.model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!st.model) { fprintf(stderr, "failed to load model\n"); return 1; }
    st.vocab   = llama_model_get_vocab(st.model);
    st.n_vocab = llama_vocab_n_tokens(st.vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = n_ctx;
    cp.n_batch    = std::max(512, MAX_TOPK);
    cp.n_seq_max  = MAX_TOPK + 1;
    cp.kv_unified = true;   // required: partial-range seq_cp asserts in split-stream KV
    st.ctx = llama_init_from_model(st.model, cp);
    if (!st.ctx) { fprintf(stderr, "failed to create context\n"); return 1; }
    st.mem     = llama_get_memory(st.ctx);
    st.n_batch = cp.n_batch;
    st.batch   = llama_batch_init((int)cp.n_batch, 0, 1);
    {
        llama_token buf[8];
        int n = llama_tokenize(st.vocab, "\n\n", 2, buf, 8, false, false);
        st.para_tokens.assign(buf, buf + std::max(n, 0));
        if (st.para_tokens.empty()) { fprintf(stderr, "failed to tokenize paragraph break\n"); return 1; }
    }
    st.eog.resize(st.n_vocab);
    st.banned.resize(st.n_vocab);
    for (int v = 0; v < st.n_vocab; v++) {
        st.eog[v] = llama_vocab_is_eog(st.vocab, v) ? 1 : 0;
        // control tokens are never legitimate prose; when EOG is masked the
        // model otherwise drains probability into them (<pad>, <tool_call|>, …)
        const llama_token_attr a = llama_vocab_get_attr(st.vocab, v);
        st.banned[v] = (!st.eog[v] && (a & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_UNUSED))) ? 1 : 0;
    }
    {
        size_t s = model_path.find_last_of('/');
        st.model_name = (s == std::string::npos) ? model_path : model_path.substr(s + 1);
    }

    httplib::Server svr;
    svr.set_read_timeout(600, 0);
    svr.set_write_timeout(600, 0);

    svr.Get("/health", [](const httplib::Request &, httplib::Response & r) {
        r.set_content("{\"status\":\"ok\"}", "application/json");
    });
    svr.Get("/v1/models", [&](const httplib::Request &, httplib::Response & r) {
        json j = { {"object", "list"}, {"data", { { {"id", st.model_name}, {"object", "model"},
                   {"owned_by", "future-entropy"} } }} };
        r.set_content(j.dump(), "application/json");
    });
    svr.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & r) {
        json body;
        try { body = json::parse(req.body); } catch (const std::exception & e) {
            r.status = 400;
            r.set_content(json{{"error", std::string("bad json: ") + e.what()}}.dump(), "application/json");
            return;
        }
        if (!body.contains("messages") || !body["messages"].is_array()) {
            r.status = 400;
            r.set_content(json{{"error", "messages array required"}}.dump(), "application/json");
            return;
        }
        gen_params gp;
        gp.max_tokens  = body.value("max_tokens", gp.max_tokens);
        gp.temp        = body.value("temperature", gp.temp);
        gp.alpha       = body.value("alpha", gp.alpha);
        gp.wave_amp    = body.value("wave_amp", gp.wave_amp);
        gp.wave_period = body.value("wave_period", gp.wave_period);
        gp.topk        = body.value("topk", gp.topk);
        gp.topn        = body.value("topn", gp.topn);
        gp.min_p       = body.value("min_p", gp.min_p);
        gp.score_temp  = body.value("score_temp", gp.score_temp);
        gp.seed        = body.value("seed", gp.seed);
        gp.fe_mode     = body.value("fe_mode", gp.fe_mode);
        gp.min_tokens  = body.value("min_tokens", gp.min_tokens);

        const std::string prompt = build_gemma_prompt(body["messages"]);

        std::lock_guard<std::mutex> g(st.lock);
        gen_result gr = generate(st, prompt, gp);
        if (!gr.error.empty()) {
            r.status = 500;
            r.set_content(json{{"error", gr.error}}.dump(), "application/json");
            return;
        }
        static long req_no = 0;
        json out = {
            {"id", "fecmpl-" + std::to_string(++req_no)},
            {"object", "chat.completion"},
            {"model", st.model_name},
            {"choices", { {
                {"index", 0},
                {"message", { {"role", "assistant"}, {"content", gr.text} }},
                {"finish_reason", gr.finish_reason},
            } }},
            {"usage", {
                {"prompt_tokens", gr.prompt_tokens},
                {"completion_tokens", gr.completion_tokens},
                {"total_tokens", gr.prompt_tokens + gr.completion_tokens},
            }},
            {"sampler", {
                {"alpha", gp.alpha}, {"wave_amp", gp.wave_amp}, {"wave_period", gp.wave_period},
                {"topk", gp.topk}, {"topn", gp.topn}, {"min_p", gp.min_p},
                {"temperature", gp.temp}, {"score_temp", gp.score_temp},
                {"fe_mode", gp.fe_mode}, {"min_tokens", gp.min_tokens},
                {"boundary_steps", gr.boundary_steps},
            }},
        };
        r.set_content(out.dump(), "application/json");
    });

    fprintf(stderr, "future-entropy-server: %s on %s:%d (ctx %d, max topk %d)\n",
            st.model_name.c_str(), host.c_str(), port, n_ctx, MAX_TOPK);
    if (!svr.listen(host, port)) { fprintf(stderr, "failed to bind %s:%d\n", host.c_str(), port); return 1; }
    return 0;
}
