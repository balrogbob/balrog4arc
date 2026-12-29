// Runs NVIDIA's Nemotron-Labs-Dory2.0-4B on the graphics unit inside the processor (Iris Xe) or on the card.
// Its 52 layers are 14 at the start, 24 that run one to four times with weights of their own only for the first pass, and 14 at the end. Three kinds: a gated delta net
// with three updates for each token (M in the pattern), attention without positions (*), and a feed-forward part (-). Every run through the 24 layers has its own recurrent
// states and attention cache. B4A_LOOP_PASSES (--loop-passes) says how often they run: 2 if not given, as NVIDIA advises.
// Kernels: kernels_xe.hpp and kernels_dory.hpp.
#pragma once
#include "kernels_dory.hpp"
#include "kernels_xe_tq.hpp"
#include "xe_parts.hpp"

namespace b4a {
template <class C> class Engine : XeParts {
    static constexpr int E = C::EMBD, FF = C::FF, H = C::HEADS, KH = C::KV_HEADS, HD = C::HEAD_DIM, R = C::RANK, W = 8, FEW = 16, MOST = 512, LAYERS = C::FIRST + C::MIDDLE + C::LAST, PER = H / KH;  // W: most tokens in a pass that predicts after each of them
    static_assert(E == xe::gdp::VH * xe::gdp::SV && H * HD == E && PER == 3);
    static constexpr size_t STATE = xe::gdp::STATE, RAW = xe::gdp::ROW, APART = RAW * (xe::gdp::TAIL + FEW), TAILS = RAW * xe::gdp::TAIL;
    struct Layer { Mat q, k, v, o, gate, alpha, beta, up, down, into, from; float *an = nullptr, *taps = nullptr, *decay = nullptr, *shift = nullptr, *norm = nullptr; };
    struct Given { float *scale = nullptr, *shift = nullptr, *gate = nullptr, *adapter = nullptr; };  // what the loop's number does to a layer: the same for all tokens
    struct Pass { Given l[LAYERS]; float *scale = nullptr, *shift = nullptr, *mix = nullptr, *gate = nullptr; };
    const int bits; const size_t ROW = 2 * xe::cache_row(bits);  // of the attention cache: 0 for int8, or 4, 3, 2 (TurboQuant); bytes for a token and head
    int ctx, rows, cap, K, V, atts = 0, gdps = 0; std::vector<Layer> L; std::vector<Pass> P; std::vector<int> slot; std::vector<xe::Cache<HD>> cache; Mat head, update; float *out_norm = nullptr, *update_bias = nullptr; std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0;
    bool prof = std::getenv("B4A_PROF") != nullptr; uint64_t reserve = 0; float *host_x, *logits_, *X, *Y, *Z, *T_, *A, *Q, *K_, *V_, *AO, *U, *QS, *PART, *raw_, *CV, *hold, *states[2], *S_, *H_, *LI, *UR; int8_t *QI, *XQ, *UQ; const float **taps, **decays, **shifts;
    int pos = 0, last_next = 0, proposed = 0, open_ = 0, now_ = 0; const float* given = nullptr; std::vector<int> best;
    static int kind(int p) { return C::PATTERN[p] == 'M' ? 0 : C::PATTERN[p] == '*' ? 1 : 2; }
    int layer_of(int v) const { return layer_of(v, K); }
    static int layer_of(int v, int k) { return v < C::FIRST ? v : v < C::FIRST + k * C::MIDDLE ? C::FIRST + (v - C::FIRST) % C::MIDDLE : v - (k - 1) * C::MIDDLE; }

    // ---- Loading
    std::vector<float> weights(const std::string& n, int r, int k) const { const Tensor& t = file.at(n); if (t.dims.size() != 2 || int(t.dims[0]) != k || int(t.dims[1]) != r) throw std::runtime_error(n + ": unexpected shape"); auto b = raw(n); std::vector<float> w(size_t(r) * k); for (int i = 0; i < r; i++) any_row(t.type, b.data() + size_t(i) * (t.bytes / r), k, w.data() + size_t(i) * k); return w; }
    struct Linear { std::vector<float> w, b; std::vector<float> operator()(const std::vector<float>& x, float plus = 0) const { std::vector<float> y(b.size()); for (size_t i = 0; i < y.size(); i++) { double s = b[i] + plus; for (size_t j = 0; j < x.size(); j++) s += double(w[i * x.size() + j]) * x[j]; y[i] = float(s); } return y; } };
    Linear linear(const std::string& n, int r, int k) const { return {weights(n + ".weight", r, k), numbers(n + ".bias", r)}; }
    void load() {
        auto ask = [&](const char* k, int64_t v) { if (file.arch_int(k, -1) != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); }; ask("block_count", LAYERS); ask("embedding_length", E); ask("feed_forward_length", FF); ask("attention.head_count", H); ask("attention.head_count_kv", KH); if (file.strs.at("dory2.layer_pattern") != C::PATTERN) throw std::runtime_error(file.path + ": other layers");
        V = C::FIRST + K * C::MIDDLE + C::LAST; for (int v = 0; v < V; v++) { const int k = kind(layer_of(v)); slot.push_back(k == 0 ? gdps++ : k == 1 ? atts++ : 0); }
        const uint64_t kv = uint64_t(atts) * KH * rows * ROW, need = file.file_size + kv + gdps * (2 * STATE + APART) * 4 + uint64_t(cap) * (3 * FF + 60000) * 4 + 100 * MiB, have = card ? free_vram(q) : free_ram(), stay = card ? std::max<uint64_t>(reserve, 512 * MiB) : 2 * GiB;
        if (need + stay > have) throw BudgetError("this model needs " + fmt_gib(need) + (card ? " of VRAM, and only " : " of system RAM, and only ") + fmt_gib(have) + " is free (" + fmt_gib(stay) + " should stay)");
        // The numbers of the loops: how far it is, and how many there are, through two small layers.
        std::vector<std::vector<float>> c; { const Linear up = linear("loop_cond_up", C::COND, 2 * C::COND), down = linear("loop_cond_down", C::COND, C::COND); const int half = C::COND / 2;
            for (int k = 0; k < K; k++) { std::vector<float> x(2 * C::COND); const double v[2] = {double(k + 1) / K, double(std::min(K, C::MAX_LOOPS)) / C::MAX_LOOPS}; for (int j = 0; j < 2; j++) for (int i = 0; i < half; i++) { const double a = 100 * v[j] * std::exp(-std::log(100.0) / half * i); x[j * C::COND + i] = float(std::cos(a)); x[j * C::COND + half + i] = float(std::sin(a)); } x = up(x); for (float& a : x) a *= 1 / (1 + std::exp(-a)); c.push_back(down(x)); } }
        P.resize(K); auto scaled = [](std::vector<float> a, const std::vector<float>& b) { for (size_t i = 0; i < a.size(); i++) a[i] *= b[i]; return a; };
        { const Linear g = linear("loop_entry_gamma", E, C::COND), b = linear("loop_entry_beta", E, C::COND), m = linear("loop_input_mix", E, C::COND), x = linear("loop_exit_gate", E, C::COND); const auto n = numbers("loop_entry_norm.weight", E); auto al = numbers("state_alpha.weight", E); for (float& a : al) a = std::max(a, 0.f) + std::log1p(std::exp(-std::fabs(a)));
          for (int k = 0; k < K; k++) { P[k].scale = place(scaled(g(c[k], 1), n)); P[k].shift = place(b(c[k])); P[k].mix = place(m(c[k])); P[k].gate = place(scaled(x(c[k], k == 0), al)); } }
        update = matrix("state_update.weight", E, E); update_bias = floats("state_update.bias", E);
        L.resize(LAYERS); for (int i = 0; i < LAYERS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; auto m = [&](const char* n, int r, int k) { return matrix(b + n + ".weight", r, k); }; const auto an = numbers(b + "attn_norm.weight", E);
            if (i < C::FIRST) l.an = place(an);
            else { l.into = m("loop_adapter_down", R, E); l.from = m("loop_adapter_up", E, R); const Linear g = linear(b + "loop_gamma", E, C::COND), s = linear(b + "loop_beta", E, C::COND), x = linear(b + "loop_gate", E, C::COND), a = linear(b + "loop_adapter_gate", R, C::COND);
                for (int k = i < C::FIRST + C::MIDDLE ? 0 : K - 1; k < K; k++) P[k].l[i] = {place(scaled(g(c[k], 1), an)), place(s(c[k])), place(x(c[k], 1)), place(a(c[k]))}; }
            if (kind(i) == 2) { l.up = m("ffn_up", FF, E); l.down = m("ffn_down", E, FF); continue; }
            if (kind(i) == 1) { l.q = m("attn_q", E, E); l.k = m("attn_k", KH * HD, E); l.v = m("attn_v", KH * HD, E); l.o = m("attn_output", E, E); continue; }
            using namespace xe::gdp; l.q = m("attn_q", QUERIES, E); l.k = m("attn_k", KEYS, E); l.v = m("attn_v", VALUES, E); l.gate = m("attn_gate", E, E); l.alpha = m("ssm_alpha", VH, E); l.beta = m("ssm_beta", UP * VH, E); l.o = m("ssm_out", E, E); l.norm = floats(b + "ssm_norm.weight", E); l.shift = floats(b + "ssm_dt.bias", VH); l.decay = floats(b + "ssm_a", VH);
            const auto f = numbers(b + "ssm_conv1d.weight", size_t(4) * CONV); std::vector<float> t(f.size()); for (int e = 0; e < CONV; e++) for (int j = 0; j < 4; j++) t[size_t(j) * CONV + e] = f[size_t(e) * 4 + j]; l.taps = place(t); }
        const std::string e = "token_embd.weight"; head = matrix(file.has("output.weight") ? "output.weight" : e, C::VOCAB, E); out_norm = floats("output_norm.weight", E); emb_store = raw(e); emb_type = file.at(e).type; emb_row = emb_store.size() / C::VOCAB;
        for (int a = 0; a < atts; a++) { const size_t n = size_t(KH) * rows, b = ROW / 2 - 4 * scales(); cache.push_back({take<int8_t>(n * b, runtime_bytes), take<int8_t>(n * b, runtime_bytes), take<float>(n * scales(), runtime_bytes), take<float>(n * scales(), runtime_bytes), rows}); }
        const size_t n = cap; auto f = [&](size_t k) { return take<float>(k, runtime_bytes); }; host_x = take<float>(n * E, runtime_bytes, true); logits_ = take<float>(size_t(W) * C::VOCAB, runtime_bytes, true); X = f(n * E); Y = f(n * E); Z = f(n * E); T_ = f(n * E); S_ = f(n * E); H_ = f(n * E); LI = f(n * E); A = f(n * R); Q = f(n * E); K_ = f(n * KH * HD); V_ = f(n * KH * HD); AO = f(n * E); U = f(n * FF);
        QS = f(n * H * xe::PARTS); QI = take<int8_t>(n * E, runtime_bytes); XQ = take<int8_t>(n * FF, runtime_bytes); UQ = take<int8_t>(size_t(W) * FF, runtime_bytes); UR = f(size_t(W) * FF / 256 * xe::REC); REC_ = f(n * FF / 256 * xe::REC); PART = f(std::max(n * H * (size_t(rows) / 1024 + 1), size_t(FEW) * H * (size_t(rows) / 128 + 1)) * 132);
        raw_ = f(n * RAW); CV = f(std::max<size_t>(n, size_t(gdps) * W) * xe::gdp::CONV); hold = f(gdps * APART); for (auto& s : states) s = f(gdps * STATE); taps = take<const float*>(gdps, runtime_bytes, true); decays = take<const float*>(gdps, runtime_bytes, true); shifts = take<const float*>(gdps, runtime_bytes, true);
        for (int v = 0; v < V; v++) if (const Layer& l = L[layer_of(v)]; l.taps) { taps[slot[v]] = l.taps; decays[slot[v]] = l.decay; shifts[slot[v]] = l.shift; } best.resize(W); reset();
    }

    // ---- Running
    int passes = 0, bulk_n = 0; double bulk_s = 0;
    void embed(int id, float* o) const { if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o); }
    // One kernel. For measuring it runs 20 times, because waiting for it takes longer than the kernel itself.
    template <class Fn> void step(const char* name, Fn&& go) { if (!timing) return go(); lap("rest"); for (int i = 0; i < 20; i++) go(); q.wait_and_throw(); const double t = secs(); laps[name] += (t - lap_t) / 20; counts[name]++; lap_t = t; }
    std::map<std::string, int> counts;
    size_t scales() const { return bits ? 1 : xe::PARTS; }  // for a row
    template <class Fn> auto with_bits(Fn&& f) const { if (bits == 4) return f(std::integral_constant<int, 4>{}); if (bits == 3) return f(std::integral_constant<int, 3>{}); return f(std::integral_constant<int, 2>{}); }
    void remember(int s, int N) { if (!bits) return xe::prepare<HD>(q, Q, K_, V_, nullptr, pos, N, H, KH, QI, QS, cache[s]); with_bits([&](auto b) { xe::prepare_tq<b()>(q, Q, K_, V_, pos, N, H, KH, QI, QS, cache[s]); }); }
    int look(int s, int N, int chunk) { if (!bits) return xe::attend<HD, PER>(q, QI, QS, cache[s], pos, N, H, KH, chunk, PART, nullptr); return with_bits([&](auto b) { return xe::attend_tq<b(), PER>(q, QI, QS, cache[s], pos, N, H, KH, chunk, PART); }); }
    // The same as layer() for up to 8 tokens, in about half as many launches.
    void few(int v, const Layer& l, const Given* c, int n, int N, int chunk) {
        const int kd = kind(layer_of(v)), s = slot[v]; const float* gate = c ? c->gate : nullptr; const Mat* o = &l.o; const int8_t* x = XQ;
        if (!c) step("norm", [&] { xe::quant(q, X, l.an, C::EPS, nullptr, E, N, XQ, REC_); });
        else { static_assert(R == xe::SUPER); step("adapter down", [&] { with(l.into.f, [&]<xe::Fmt F> { xe::adapt_down<F>(q, l.into.w, l.into.sup, R, E, X, c->scale, c->shift, C::EPS, A, N); }); });
            step("adapter up", [&] { with(l.from.f, [&]<xe::Fmt F> { xe::adapt_up<F>(q, l.from.w, l.from.sup, E, X, c->scale, c->shift, C::EPS, A, c->adapter, N, XQ, REC_); }); }); }
        if (kd == 2) { step("up", [&] { with(l.up.f, [&]<xe::Fmt F> { auto go = [&]<int T>(std::integral_constant<int, T>) { xe::mul_square<F, T>(q, l.up.w, l.up.sup, FF, E, XQ, REC_, UQ, UR, N); }; if (N % 4 == 0) go(std::integral_constant<int, 4>{}); else if (N == 2) go(std::integral_constant<int, 2>{}); else go(std::integral_constant<int, 1>{}); }); }); o = &l.down; x = UQ; }
        else if (kd == 1) { int chunks = 0; step("q, k, v", [&] { xe::mul_all<3>(q, {part(l.q, Q), part(l.k, K_), part(l.v, V_)}, E, XQ, REC_, N); }); step("into the cache", [&] { remember(s, N); });
            step("attention", [&] { chunks = look(s, N, chunk); }); step("joining", [&] { if (bits) xe::join_quant_tq(q, PART, chunks, H, N, XQ, REC_); else xe::join_quant<HD>(q, PART, chunks, H, N, XQ, REC_); }); }
        else { using namespace xe::gdp; float *tail = hold + s * APART, *r = tail + TAILS; const int S = int(RAW); step("six", [&] { xe::mul_all<6>(q, {part(l.v, r, S), part(l.k, r + VALUES, S), part(l.q, r + VALUES + KEYS, S), part(l.alpha, r + ALPHA, S), part(l.beta, r + BETA, S), part(l.gate, Z)}, E, XQ, REC_, N); });
            step("updates", [&] { mix_run(q, states[now_] + s * STATE, states[now_ ^ 1] + s * STATE, r, tail, l.taps, n, l.decay, l.shift, AO); }); step("closing", [&] { close_quant(q, AO, Z, l.norm, C::EPS, N, XQ, REC_); }); }
        step(kd == 2 ? "down" : "out", [&] { with(o->f, [&]<xe::Fmt F> { xe::mul<F>(q, o->w, o->sup, o->R, o->K, x, kd == 2 ? UR : REC_, X, N, nullptr, true, 0, gate); }); });
    }
    // Layer v of all that run, with what the loop's number does to it, if anything. n tokens, N rows.
    void layer(int v, const Pass* pass, int n, int N, int chunk) {
        const int p = layer_of(v), s = slot[v]; const Layer& l = L[p]; const Given* c = pass ? &pass->l[p] : nullptr; auto small = [&](const float* x, int k) { xe::quant(q, x, nullptr, 0, nullptr, k, N, XQ, REC_); };
        if (N <= W) return few(v, l, c, n, N, chunk);
        if (!c) xe::quant(q, X, l.an, C::EPS, nullptr, E, N, XQ, REC_);
        else { xe::shifted_quant(q, X, c->scale, c->shift, C::EPS, T_, E, N, XQ, REC_); times(l.into, XQ, A, N); xe::quant(q, A, nullptr, 0, nullptr, R, N, XQ, REC_, c->adapter); times(l.from, XQ, T_, N, nullptr, true); small(T_, E); } lap("norm and adapter");
        float* to = c ? Y : X;
        if (kind(p) == 2) { times(l.up, XQ, U, N); lap("up"); xe::quant(q, U, nullptr, 0, nullptr, FF, N, XQ, REC_, nullptr, true); lap("small"); times(l.down, XQ, to, N, nullptr, !c); lap("down"); }
        else if (kind(p) == 1) { xe::mul_all<3>(q, {part(l.q, Q), part(l.k, K_), part(l.v, V_)}, E, XQ, REC_, N); lap("q, k, v"); remember(s, N); const int chunks = look(s, N, chunk); if (bits) xe::join_quant_tq(q, PART, chunks, H, N, XQ, REC_); else xe::join_quant<HD>(q, PART, chunks, H, N, XQ, REC_); lap("attention"); times(l.o, XQ, to, N, nullptr, !c); lap("out"); }
        else { using namespace xe::gdp; float *tail = hold + s * APART, *r = n <= FEW ? tail + TAILS : raw_; const int S = int(RAW);
            if (N > FEW) { times(l.v, XQ, r, N, nullptr, false, S); times(l.k, XQ, r + VALUES, N, nullptr, false, S); times(l.q, XQ, r + VALUES + KEYS, N, nullptr, false, S); times(l.alpha, XQ, r + ALPHA, N, nullptr, false, S); times(l.beta, XQ, r + BETA, N, nullptr, false, S); times(l.gate, XQ, Z, N); }  // 16 rows at once
            else xe::mul_all<6>(q, {part(l.v, r, S), part(l.k, r + VALUES, S), part(l.q, r + VALUES + KEYS, S), part(l.alpha, r + ALPHA, S), part(l.beta, r + BETA, S), part(l.gate, Z)}, E, XQ, REC_, N); lap("six");
            mix(q, r, tail, 0, 1, n, taps + s, CV); lap("convolution"); run(q, states[now_] + s * STATE, states[now_ ^ 1] + s * STATE, CV, r, 0, 1, n, decays + s, shifts + s, AO); if (n > FEW) keep_tail(q, r, tail, 0, 1, n); lap("updates"); close(q, AO, Z, l.norm, C::EPS, N); small(AO, E); lap("small"); times(l.o, XQ, to, N, nullptr, !c); lap("out"); }
        if (c) { xe::add_gated(q, Y, c->gate, X, E, N); lap("small"); }
    }
    // Runs n tokens from position pos on. N of them in the kernels, which want 1, 2, 4, 8 or a multiple of 16: the last ones are copies, and the next pass writes over their rows. The recurrent states only see n. Nothing counts before settle().
    template <class Fn> void body(const int* t, int n, Fn&& after) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); const int N = n <= 2 ? n : n <= 4 ? 4 : n <= 8 ? 8 : (n + 15) / 16 * 16; parallel_for((n + 15) / 16, [&](int g) { for (int i = g * 16; i < std::min(n, g * 16 + 16); i++) embed(t[i], host_x + size_t(i) * E); }, n > 16 ? 4 : 1);
        for (int i = n; i < N; i++) std::memcpy(host_x + size_t(i) * E, host_x + size_t(n - 1) * E, size_t(E) * 4); const size_t bytes = size_t(N) * E * 4; q.memcpy(X, host_x, bytes); const int chunk = N <= FEW ? 128 : 1024; int v = 0; if (timing) { q.wait_and_throw(); lap_t = secs(); } open_ = 0;
        for (int i = 0; i < C::FIRST; i++, v++) { layer(v, nullptr, n, N, chunk); after(v); } q.memcpy(H_, X, bytes); q.memcpy(S_, X, bytes);
        for (int k = 0; k < K; k++) { const Pass& p = P[k]; xe::add_rows(q, S_, H_, LI, E, N); if (k == 0) q.memcpy(X, LI, bytes); else xe::shifted_norm(q, LI, p.scale, p.shift, C::EPS, H_, p.mix, X, E, N); lap("small");
            for (int i = 0; i < C::MIDDLE; i++, v++) { layer(v, &p, n, N, chunk); after(v); }
            xe::quant(q, LI, nullptr, 0, nullptr, E, N, XQ, REC_); times(update, XQ, Y, N, update_bias); xe::advance(q, Y, X, p.gate, S_, E, N); lap("loop state"); }
        q.memcpy(X, S_, bytes); for (int i = 0; i < C::LAST; i++, v++) { layer(v, &P[K - 1], n, N, chunk); after(v); } open_ = n;
    }
    void body(const int* t, int n) { body(t, n, [](int) {}); }
    // The first n tokens of the last pass count. If that is not all of them, the recurrent layers go over those again from the states before.
    void settle(int n) {
        const int all = std::exchange(open_, 0); if (n < 1 || n > all) throw std::logic_error("nothing to accept"); float* r = hold + TAILS;
        if (n < all) { xe::gdp::mix(q, r, hold, APART, gdps, n, taps, CV, false); xe::gdp::run(q, states[now_], states[now_ ^ 1], CV, r, APART, gdps, n, decays, shifts, nullptr); }
        if (all <= FEW) xe::gdp::keep_tail(q, r, hold, APART, gdps, n); now_ ^= 1; pos += n;
    }
    void finish(int row, int n) {  // logits after n rows (1 to W)
        const int N = n <= 2 ? n : n <= 4 ? 4 : 8; xe::quant(q, X + size_t(row) * E, out_norm, C::EPS, nullptr, E, N, XQ, REC_); times(head, XQ, logits_, N); q.wait_and_throw(); lap("head");
        for (int i = 0; i < n; i++) { const float* l = logits_ + size_t(i) * C::VOCAB; best[i] = int(std::max_element(l, l + C::VOCAB) - l); } passes++;
    }
    double sent = 0; void pass(const int* t, int n) { const double a = secs(); body(t, n); sent += secs() - a; finish(0, n); }
    void bulk(const int* t, int n) { const double a = secs(); body(t, n); settle(n); q.wait_and_throw(); bulk_n += n; bulk_s += secs() - a; }
    static int passes_wanted() { const char* s = std::getenv("B4A_LOOP_PASSES"); const int k = s && *s ? std::atoi(s) : 2; if (k < 1 || k > C::MAX_LOOPS) throw std::runtime_error("this model runs its loop 1 to " + std::to_string(C::MAX_LOOPS) + " times, not " + s); return k; }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double scale, const KvPair& kv, bool, int batch) : XeParts(qq, path), bits(std::string(kv.name) == "int8" ? 0 : kv.name[2] - '0'), ctx((context + 15) / 16 * 16), rows((ctx + 32 + 15) / 16 * 16), cap(std::clamp(batch / 32 * 32, 32, MOST)), K(passes_wanted()), reserve(o.reserve) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); if (scale > 1) throw BudgetError("this model reads at most " + std::to_string(file.arch_int("context_length", 0)) + " tokens"); if (!o.mtp.empty()) throw std::runtime_error("this model has no drafter");
        try { load(); } catch (...) { release(); throw; }
    }
    ~Engine() { try { q.wait(); } catch (...) {} release(); }
    void reset() { q.wait_and_throw(); q.memset(states[now_], 0, gdps * STATE * 4); q.memset(hold, 0, gdps * APART * 4); q.wait_and_throw(); pos = last_next = proposed = hint_n = open_ = 0; }
    int eval(const int* t, int n, float* logits) {
        const int lots = n > W ? (n - 1) / 16 * 16 : 0; for (int i = 0; i < lots;) { const int k = std::min(cap, lots - i); bulk(t + i, k); i += k; } for (int i = lots; i < n;) { const int k = std::min(n - i, FEW); body(t + i, k); finish(k - 1, 1); settle(k); i += k; }
        if (logits) std::memcpy(logits, logits_, size_t(C::VOCAB) * 4); return last_next = best[0];
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); for (int i = 0; i < n;) { const int k = std::min(cap, n - i); bulk(t + i, k); i += k; } }
    void feed(const int*, int, const float*, const int*, int) { throw std::runtime_error("this model takes only text"); }
    // Guesses come only from outside: see echo.hpp.
    static constexpr int HINT_PAYS = 120;  // reading the weights from RAM takes most of a pass, whether for one token or eight
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; n = std::min({n, W - 1, ctx - pos - 1}); hint_n = n >= 5 ? n : std::min(n, 3); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int, int* out) { int t[W]; const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); int n = 0; while (n < size && best[n] == t[n + 1]) n++; settle(n + 1); std::copy(best.begin(), best.begin() + n + 1, out); last_next = out[n]; return n + 1; }
    int propose(int token, int, int* t, const float** logits) { const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); proposed = size + 1; *logits = logits_; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); settle(n); proposed = 0; }

    // ---- Checkpoints: the recurrent states, and for a whole one also the attention caches. Rows of those stay until others take their place.
    struct MarkTop { int pos, last, loops; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { return bytes_to(V, K, whole, p); }
    // Where layer v's part begins in a checkpoint made with k loops.
    size_t bytes_to(int v, int k, bool whole, int p) const { size_t b = 0; for (int i = 0; i < v; i++) { const int t = kind(layer_of(i, k)); b += t == 0 ? (STATE + TAILS) * 4 : t == 1 && whole ? size_t(KH) * ((p + 15) / 16 * 16) * ROW : 0; } return b; }
    // A checkpoint made with another number of loops: each loop takes over what the one that was as far along had. Close to what reading again would give, not the same.
    void carry(Mark& m) const {
        const int J = m.loops; const size_t size = mark_bytes(m.whole, m.pos); auto d = std::make_unique_for_overwrite<uint8_t[]>(size);
        for (int v = 0; v < V; v++) { int from = v; if (v >= C::FIRST + K * C::MIDDLE) from = v - (K - J) * C::MIDDLE; else if (v >= C::FIRST) { const int k = (v - C::FIRST) / C::MIDDLE, j = ((k + 1) * J + K - 1) / K - 1; from = v - (k - j) * C::MIDDLE; }
            const size_t a = bytes_to(from, J, m.whole, m.pos), n = bytes_to(from + 1, J, m.whole, m.pos) - a, b = bytes_to(v, K, m.whole, m.pos); std::memcpy(d.get() + b, m.data.get() + a, n); }
        m.data = std::move(d); m.size = size; m.loops = K; }
    void move(uint8_t* at, bool out, int p, bool whole) { const size_t n = whole ? (p + 15) / 16 * 16 : 0; auto copy = [&](void* g, size_t b) { if (out) q.memcpy(at, g, b); else q.memcpy(g, at, b); at += b; };
        for (int v = 0; v < V; v++) if (const int k = kind(layer_of(v)), s = slot[v]; k == 0) { copy(states[now_] + s * STATE, STATE * 4); copy(hold + s * APART, TAILS * 4); }
            else if (k == 1 && n) for (int h = 0; h < KH; h++) { const auto& c = cache[s]; const size_t a = size_t(h) * rows; const size_t b = ROW / 2 - 4 * scales(), f = scales(); copy(c.k + a * b, n * b); copy(c.v + a * b, n * b); copy(c.ks + a * f, n * f * 4); copy(c.vs + a * f, n * f * 4); } q.wait_and_throw(); }
    Mark* mark(bool whole) { q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{{pos, last_next, K, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) { auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->loops < 1 || k->loops > C::MAX_LOOPS || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != bytes_to(V + (k->loops - K) * C::MIDDLE, k->loops, k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (k.loops != K) carry(k); if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = open_ = 0; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "B4ADO1 %s", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (auto& c : cache) { q.memset(c.ks, 0, size_t(KH) * rows * scales() * 4); q.memset(c.vs, 0, size_t(KH) * rows * scales() * 4); } q.wait_and_throw(); pos = cached; }  // for speed tests: the skipped positions are empty
    void trace(int token) { std::vector<float> a(E); body(&token, 1, [&](int i) { q.memcpy(a.data(), X, size_t(E) * 4).wait_and_throw(); double s = 0; for (float x : a) s += double(x) * x; printf("layer %d (%d%c): %.4f %.4f %.4f ... %.4f rms %.5f\n", i, layer_of(i), C::PATTERN[layer_of(i)], a[0], a[1], a[2], a[E - 1], std::sqrt(s / E)); }); finish(0, 1); printf("next %d\n", best[0]); fflush(stdout); settle(1); }
    void save_profile(const std::string&) { throw std::runtime_error("this model has no experts"); }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    Status status() { return {pos, ctx, ctx, 0, 0, 0, gib(dense_bytes + runtime_bytes), gib(runtime_bytes), gib(dense_bytes), 0, gib(card ? free_vram(q) : free_ram())}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "on " << q.get_device().template get_info<sycl::info::device::name>() << " | " << K << (K == 1 ? " loop" : " loops") << " | context " << ctx << " (KV " << (bits ? "tq" + std::to_string(bits) : std::string("int8")) << ") | " << (card ? "VRAM " : "system RAM ") << gib(dense_bytes + runtime_bytes) << " GiB (runtime " << gib(runtime_bytes) << ", weights " << gib(dense_bytes) << "), free " << gib(card ? free_vram(q) : free_ram()) << " GiB";
        if (bulk_n) s << " | " << bulk_n << " prompt tokens in batches of up to " << cap << " at " << bulk_n / bulk_s << " tok/s";
        if (prof && passes && pos + 512 < ctx) for (int n : {1, 4, 8, cap}) { std::vector<int> t(n, 100); auto go = [&] { if (n <= W) pass(t.data(), n); else { body(t.data(), n); q.wait_and_throw(); } }; laps.clear(); timing = true; for (int i = 0; i < 3; i++) { if (i == 1) { laps.clear(); counts.clear(); } go(); } timing = false; double all = 0; s << "\n  pass of " << n << ":"; for (auto& [k, x] : laps) { s << " " << k << " " << x * 500; if (counts[k]) s << " (" << counts[k] / 2 << " x " << x * 1e6 / counts[k] << " us)"; s << ","; all += x * 500; }
            sent = 0; const double a = secs(); for (int i = 0; i < 3; i++) go(); s << " together " << all << " ms, without waiting " << (secs() - a) / 3 * 1000 << " ms, of them " << sent / 3 * 1000 << " to send the kernels"; }
        return s.str();
    }
};
} // namespace b4a
