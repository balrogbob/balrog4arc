// Runs small dense models of the Qwen2 kind (VibeThinker-3B), Qwen3 and LFM3 on a graphics unit without XMX, such as the Iris Xe inside a processor, so that the graphics card
// stays free for a large model. All its memory is system RAM then. LFM3 can run on the card too, with the same kernels.
// LFM3 has layers of two kinds, attention (every position, or a window of the last ones) and a short convolution, and a norm after each half of a layer as well as before.
// Matrices: Q4_K, Q5_K and Q6_K. Kernels: kernels_xe.hpp.
#pragma once
#include "xe_parts.hpp"
#include "kernels_xe_tq.hpp"

namespace b4a {

template <class C> class Engine : XeParts {
    static constexpr int E = C::EMBD, FF = C::FF, H = C::HEADS, KH = C::KV_HEADS, HD = C::HEAD_DIM, W = 8, MOST = 512, TAPS = [] { if constexpr (requires { C::TAPS; }) return C::TAPS; else return 1; }();  // W: most tokens in a pass that predicts after each of them
    static constexpr bool LFM = TAPS > 1; static constexpr int kind(int i) { if constexpr (LFM) return C::KIND[i]; else return 1; }  // 0: convolution, 1: attention, 2: attention in a window
    static constexpr int count(bool conv) { int n = 0; for (int i = 0; i < C::LAYERS; i++) n += (kind(i) == 0) == conv; return n; } static constexpr int ATT = count(false), CONVS = count(true), WIDE = LFM ? 3 * E : 0;
    struct Layer { Mat q, k, v, o, gate, up, down, heads; float *pn = nullptr, *pf = nullptr, *qn = nullptr, *kn = nullptr, *taps = nullptr, *ring = nullptr; float *an = nullptr, *fn = nullptr, *qb = nullptr, *kb = nullptr, *vb = nullptr; xe::Cache<HD> c{}; };
    const int bits; const size_t ROW = 2 * xe::cache_row(bits);  // of the attention cache: 0 for int8, or 4, 3, 2 (TurboQuant); bytes for a token and head
    int ctx, rows, cap; std::vector<Layer> L; Mat head; float* out_norm = nullptr; std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0;
    bool prof = std::getenv("B4A_PROF") != nullptr;
    uint64_t reserve = 0; float *IP = nullptr, *Y = nullptr, *HG = nullptr, *CW = nullptr; float *host_x, *logits_, *X, *Q, *K_, *V, *AO, *G, *U, *CS, *QS, *PART; int8_t *QI, *XQ; size_t part_size = 0; int pos = 0, last_next = 0, proposed = 0; const float* given = nullptr; std::vector<int> best;

    // ---- Loading
    void load() {
        auto ask = [&](const char* k, int64_t v) { if (file.arch_int(k, -1) != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); }; ask("block_count", C::LAYERS); ask("embedding_length", E); ask("feed_forward_length", FF); ask("attention.head_count", H); if (!LFM) ask("attention.head_count_kv", KH);
        const uint64_t cache = uint64_t(ATT) * KH * rows * ROW + uint64_t(CONVS) * xe::RING * E * 4, need = file.file_size + cache + (LFM ? 500 : 300) * MiB, have = card ? free_vram(q) : free_ram(); const uint64_t stay = card ? std::max<uint64_t>(reserve, 512 * MiB) : 2 * GiB; if (need + stay > have) throw BudgetError("this model needs " + fmt_gib(need) + (card ? " of VRAM, and only " : " of system RAM, and only ") + fmt_gib(have) + " is free (" + fmt_gib(stay) + " should stay)");
        L.resize(C::LAYERS); for (int i = 0; i < C::LAYERS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; const size_t n = size_t(KH) * rows;
            if constexpr (LFM) {
                l.an = floats(b + "attn_norm.weight", E); l.fn = floats(b + "ffn_norm.weight", E); l.pn = floats(b + "post_attention_norm.weight", E); l.pf = floats(b + "post_ffw_norm.weight", E); l.gate = matrix(b + "ffn_gate.weight", FF, E); l.up = matrix(b + "ffn_up.weight", FF, E); l.down = matrix(b + "ffn_down.weight", E, FF);
                if (kind(i) == 0) { l.q = matrix(b + "shortconv.in_proj.weight", 3 * E, E); l.o = matrix(b + "shortconv.out_proj.weight", E, E); auto r = raw(b + "shortconv.conv.weight"); if (r.size() != size_t(TAPS) * E * 4) throw std::runtime_error(b + "shortconv.conv: unexpected shape"); std::vector<float> t(size_t(TAPS) * E); const float* f = reinterpret_cast<const float*>(r.data()); for (int e = 0; e < E; e++) for (int j = 0; j < TAPS; j++) t[size_t(j) * E + e] = f[size_t(e) * TAPS + j]; l.taps = take<float>(t.size(), dense_bytes); q.memcpy(l.taps, t.data(), r.size()).wait(); l.ring = take<float>(size_t(xe::RING) * E, runtime_bytes); continue; }
                l.qn = floats(b + "attn_q_norm.weight", HD); l.kn = floats(b + "attn_k_norm.weight", HD); l.heads = matrix(b + "attn_gate.weight", H, E);
                l.q = matrix(b + "attn_q.weight", H * HD, E); l.k = matrix(b + "attn_k.weight", KH * HD, E); l.v = matrix(b + "attn_v.weight", KH * HD, E); l.o = matrix(b + "attn_output.weight", E, H * HD);
            } else { l.q = matrix(b + "attn_q.weight", H * HD, E); l.k = matrix(b + "attn_k.weight", KH * HD, E); l.v = matrix(b + "attn_v.weight", KH * HD, E); l.o = matrix(b + "attn_output.weight", E, H * HD); l.gate = matrix(b + "ffn_gate.weight", FF, E); l.up = matrix(b + "ffn_up.weight", FF, E); l.down = matrix(b + "ffn_down.weight", E, FF);
            l.an = floats(b + "attn_norm.weight", E); l.fn = floats(b + "ffn_norm.weight", E); if (file.has(b + "attn_q_norm.weight")) { auto a = numbers(b + "attn_q_norm.weight", HD), k = numbers(b + "attn_k_norm.weight", HD); balance_keys(a, k); l.qn = place(a); l.kn = place(k); }  /* Qwen3 */ else { l.qb = floats(b + "attn_q.bias", H * HD); auto a = numbers(b + "attn_q.bias", H * HD), k = numbers(b + "attn_k.bias", KH * HD); std::vector<float> qt, kt; balance_biases(a, k, H, KH, HD, qt, kt); l.qn = place(qt); l.kn = place(kt); l.kb = place(k); l.vb = floats(b + "attn_v.bias", KH * HD); } }
            l.c = {take<int8_t>(n * wide(), runtime_bytes), take<int8_t>(n * wide(), runtime_bytes), take<float>(n * scales(), runtime_bytes), take<float>(n * scales(), runtime_bytes), rows}; }
        const std::string e = "token_embd.weight"; head = matrix(file.has("output.weight") ? "output.weight" : e, C::VOCAB, E); out_norm = floats("output_norm.weight", E); emb_store = raw(e); emb_type = file.at(e).type; emb_row = emb_store.size() / C::VOCAB;
        const size_t n = cap; host_x = take<float>(n * E, runtime_bytes, true); logits_ = take<float>(size_t(W) * C::VOCAB, runtime_bytes, true); X = take<float>(n * E, runtime_bytes); Q = take<float>(n * H * HD, runtime_bytes); K_ = take<float>(n * KH * HD, runtime_bytes); V = take<float>(n * KH * HD, runtime_bytes); AO = take<float>(n * H * HD, runtime_bytes); G = take<float>(n * FF, runtime_bytes); U = take<float>(n * FF, runtime_bytes);
        QS = take<float>(n * H * xe::PARTS, runtime_bytes); QI = take<int8_t>(n * H * HD, runtime_bytes); XQ = take<int8_t>(n * std::max(FF, H * HD), runtime_bytes); REC_ = take<float>(n * std::max(FF, H * HD) / 256 * xe::REC, runtime_bytes); part_size = n * H * (size_t(rows) / 1024 + 1) * 132; part_size = std::max(part_size, size_t(W) * H * (size_t(rows) / 128 + 1) * 132); PART = take<float>(part_size, runtime_bytes); if (LFM) { IP = take<float>(n * WIDE, runtime_bytes); Y = take<float>(n * E, runtime_bytes); HG = take<float>(n * H, runtime_bytes); }
        auto turns = [&](double base, const std::vector<float>& slower) { float* c = take<float>(size_t(rows) * HD, runtime_bytes); std::vector<float> t(size_t(rows) * HD); for (int p = 0; p < rows; p++) for (int i = 0; i < HD / 2; i++) { const double a = p * std::pow(base, -2.0 * i / HD) / (slower.empty() ? 1.0 : double(slower[i])); t[size_t(p) * HD + i] = float(std::cos(a)); t[size_t(p) * HD + HD / 2 + i] = float(std::sin(a)); } q.memcpy(c, t.data(), t.size() * 4).wait(); return c; };
        std::vector<float> slower; if (LFM) { auto r = raw("rope_freqs.weight"); slower.resize(HD / 2); if (r.size() != slower.size() * 4) throw std::runtime_error("rope_freqs: unexpected shape"); std::memcpy(slower.data(), r.data(), r.size()); } CS = turns(C::ROPE_BASE, slower); if constexpr (LFM) CW = turns(C::ROPE_WINDOW, {}); best.resize(W);
    }

    // ---- Running
    size_t scales() const { return bits ? 1 : xe::PARTS; } size_t wide() const { return ROW / 2 - 4 * scales(); }  // of a key or a value: scales, and bytes without them
    template <class Fn> auto with_bits(Fn&& f) const { if (bits == 4) return f(std::integral_constant<int, 4>{}); if (bits == 3) return f(std::integral_constant<int, 3>{}); return f(std::integral_constant<int, 2>{}); }
    void remember(const Layer& l, int N, const float* cs, float eps) { if (!bits) return xe::prepare<HD>(q, Q, K_, V, cs, pos, N, H, KH, QI, QS, l.c, l.qn, l.kn, eps); with_bits([&](auto b) { xe::prepare_tq<b()>(q, Q, K_, V, pos, N, H, KH, QI, QS, l.c, cs, l.qn, l.kn, eps); }); }
    int look(const Layer& l, int N, int chunk, int window = 1 << 30) { if (!bits) return xe::attend<HD>(q, QI, QS, l.c, pos, N, H, KH, chunk, PART, nullptr, window); return with_bits([&](auto b) { return xe::attend_tq<b(), 2>(q, QI, QS, l.c, pos, N, H, KH, chunk, PART, window); }); }
    void answers(const Layer& l, int N, int chunk, int window = 1 << 30) { if (!bits) { xe::attend<HD>(q, QI, QS, l.c, pos, N, H, KH, chunk, PART, AO, window); return; } const int chunks = look(l, N, chunk, window); xe::join_tq(q, PART, chunks, H, N, AO); }  // -> AO
    int passes = 0, bulk_n = 0; double bulk_s = 0;
    void embed(int id, float* o) const { if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o); }
    // Runs n tokens from position pos on. N of them in the kernels, which want 1, 2, 4, 8 or a multiple of 16: the last ones are copies, and the next pass writes over their rows.
    template <class Fn> void body(const int* t, int n, Fn&& after) {
        if (pos + n > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); int N = n <= 2 ? n : n <= 4 ? 4 : n <= 8 ? 8 : (n + 15) / 16 * 16; if (n > 16) parallel_for((n + 15) / 16, [&](int g) { for (int i = g * 16; i < std::min(n, g * 16 + 16); i++) embed(t[i], host_x + size_t(i) * E); }, 4); else for (int i = 0; i < n; i++) embed(t[i], host_x + size_t(i) * E);
        for (int i = n; i < N; i++) std::memcpy(host_x + size_t(i) * E, host_x + size_t(n - 1) * E, size_t(E) * 4); q.memcpy(X, host_x, size_t(N) * E * 4); const int chunk = N <= W ? 128 : 1024; if (timing) { q.wait_and_throw(); lap_t = secs(); }
        for (int i = 0; i < C::LAYERS; i++) { Layer& l = L[i];
            if constexpr (LFM) {
                xe::quant(q, X, l.an, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); times(l.q, XQ, kind(i) ? Q : IP, N); lap("q");
                if (!kind(i)) { xe::conv_in(q, IP, l.ring, pos, E, N); xe::conv_out<TAPS>(q, IP, l.ring, l.taps, pos, E, N, AO); lap("convolution"); }
                else { times(l.k, XQ, K_, N); times(l.v, XQ, V, N); times(l.heads, XQ, HG, N); lap("k, v"); const bool w = kind(i) == 2; remember(l, N, w ? CW : CS, C::EPS); lap("rotate"); answers(l, N, chunk, w ? C::WINDOW : 1 << 30); xe::gate_heads<HD>(q, AO, HG, H, N); lap("attention"); }
                xe::quant(q, AO, nullptr, 0, nullptr, l.o.K, N, XQ, REC_); lap("norm"); times(l.o, XQ, Y, N); lap("out"); xe::add_normed(q, Y, l.pn, C::EPS, X, E, N);
                xe::quant(q, X, l.fn, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); times(l.gate, XQ, G, N); times(l.up, XQ, U, N); lap("gate, up"); xe::quant(q, U, nullptr, 0, G, FF, N, XQ, REC_); lap("norm"); times(l.down, XQ, Y, N); lap("down"); xe::add_normed(q, Y, l.pf, C::EPS, X, E, N); lap("norm"); after(i); continue; }
            if constexpr (!LFM && H * HD % xe::SUPER == 0) if (N <= W) {  // the same in fewer launches, which is what a token waits for
                auto part = [](const Mat& m, float* y, const float* bias = nullptr) { return xe::Part{m.w, m.sup, y, m.R, m.R, m.f, bias}; };
                xe::quant(q, X, l.an, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); xe::mul_all<3>(q, {part(l.q, Q, l.qb), part(l.k, K_, l.kb), part(l.v, V, l.vb)}, E, XQ, REC_, N); lap("q, k, v");
                remember(l, N, CS, l.kb ? -1.f : C::EPS); lap("rotate"); const int chunks = look(l, N, chunk); lap("attention");
                if (bits) xe::join_quant_tq(q, PART, chunks, H, N, XQ, REC_); else xe::join_quant<HD>(q, PART, chunks, H, N, XQ, REC_); lap("joining"); times(l.o, XQ, X, N, nullptr, true); lap("out");
                xe::quant(q, X, l.fn, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); xe::mul_all<2>(q, {part(l.gate, G), part(l.up, U)}, E, XQ, REC_, N); lap("gate, up"); xe::quant(q, U, nullptr, 0, G, FF, N, XQ, REC_); lap("norm"); times(l.down, XQ, X, N, nullptr, true); lap("down"); continue; }
            xe::quant(q, X, l.an, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); times(l.q, XQ, Q, N, l.qb); lap("q"); times(l.k, XQ, K_, N, l.kb); times(l.v, XQ, V, N, l.vb); lap("k, v");
            remember(l, N, CS, l.kb ? -1.f : C::EPS); lap("rotate"); answers(l, N, chunk); lap("attention"); xe::quant(q, AO, nullptr, 0, nullptr, H * HD, N, XQ, REC_); lap("norm"); times(l.o, XQ, X, N, nullptr, true); lap("out");
            xe::quant(q, X, l.fn, C::EPS, nullptr, E, N, XQ, REC_); lap("norm"); times(l.gate, XQ, G, N); times(l.up, XQ, U, N); lap("gate, up"); xe::quant(q, U, nullptr, 0, G, FF, N, XQ, REC_); lap("norm"); times(l.down, XQ, X, N, nullptr, true); lap("down"); after(i); }
    }
    void body(const int* t, int n) { body(t, n, [](int) {}); }
    void finish(int row, int n) {  // logits after n rows (1 to W)
        const int N = n <= 2 ? n : n <= 4 ? 4 : 8; xe::quant(q, X + size_t(row) * E, out_norm, C::EPS, nullptr, E, N, XQ, REC_); times(head, XQ, logits_, N); q.wait_and_throw(); lap("head");
        for (int i = 0; i < n; i++) { const float* l = logits_ + size_t(i) * C::VOCAB; best[i] = int(std::max_element(l, l + C::VOCAB) - l); } passes++;
    }
    void pass(const int* t, int n) { body(t, n); finish(0, n); }
    void bulk(const int* t, int n) { const double a = secs(); body(t, n); q.wait_and_throw(); pos += n; bulk_n += n; bulk_s += secs() - a; }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double scale, const KvPair& kv, bool, int batch) : XeParts(qq, path), bits(std::string(kv.name) == "int8" ? 0 : kv.name[2] - '0'), ctx((context + 15) / 16 * 16), rows((ctx + 32 + 15) / 16 * 16), cap(std::clamp(batch / 32 * 32, 32, MOST)), reserve(o.reserve) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); if (scale > 1) throw BudgetError("this model reads at most " + std::to_string(file.arch_int("context_length", 0)) + " tokens"); if (!o.mtp.empty()) throw std::runtime_error("this model has no drafter");
        try { load(); } catch (...) { release(); throw; }
    }
    ~Engine() { try { q.wait(); } catch (...) {} release(); }
    void reset() { q.wait_and_throw(); pos = last_next = proposed = hint_n = 0; }
    int eval(const int* t, int n, float* logits) {
        const int lots = n > W ? (n - 1) / 16 * 16 : 0; for (int i = 0; i < lots;) { const int k = std::min(cap, lots - i); bulk(t + i, k); i += k; } for (int i = lots; i < n;) { const int k = std::min(n - i, 16); body(t + i, k); finish(k - 1, 1); pos += k; i += k; }
        if (logits) std::memcpy(logits, logits_, size_t(C::VOCAB) * 4); return last_next = best[0];
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); for (int i = 0; i < n;) { const int k = std::min(cap, n - i); bulk(t + i, k); i += k; } }
    void feed(const int* t, int n, const float* r, const int*, int) { if (n < 1 || !r) throw std::logic_error("feed: bad batch"); given = r; try { for (int i = 0; i < n;) { const int k = std::min(cap, n - i); bulk(t + i, k); i += k; } } catch (...) { given = nullptr; throw; } given = nullptr; }
    // For speech: feeds a token, or a row in its place, and gives the state after the last norm instead of a prediction.
    void state(int token, const float* row, float* out) {
        given = row; const int t = row ? -1 : token; try { body(&t, 1); } catch (...) { given = nullptr; throw; } given = nullptr; q.memcpy(host_x, X, size_t(E) * 4); if (norm_host.empty()) { norm_host.resize(E); q.memcpy(norm_host.data(), out_norm, size_t(E) * 4); } q.wait_and_throw(); pos++;
        double s = 0; for (int i = 0; i < E; i++) s += double(host_x[i]) * host_x[i]; const float f = float(1 / std::sqrt(s / E + C::EPS)); for (int i = 0; i < E; i++) out[i] = host_x[i] * f * norm_host[i]; }
    std::vector<float> norm_host;
    // Guesses come only from outside: see echo.hpp.
    static constexpr int HINT_PAYS = 120;  // 8 tokens take 1.16 times as long as one: reading the weights from RAM is most of it
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; n = std::min({n, W - 1, ctx - pos - 1}); hint_n = n >= 5 ? n : std::min(n, 3); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int, int* out) { int t[W]; const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); int n = 0; while (n < size && best[n] == t[n + 1]) n++; pos += n + 1; std::copy(best.begin(), best.begin() + n + 1, out); last_next = out[n]; return n + 1; }
    int propose(int token, int, int* t, const float** logits) { const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); proposed = size + 1; *logits = logits_; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); pos += n; proposed = 0; }

    // Goes back to the first n tokens. The next call must feed at least one.
    int back(int n) { if (LFM || n < 1 || n > pos) return 0; q.wait_and_throw(); pos = n; proposed = hint_n = 0; return 1; }
    // ---- Checkpoints. Going back only needs the position: rows of the cache stay until others take their place. A whole checkpoint has them too.
    struct MarkTop { int pos, last; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { return (whole ? size_t(ATT) * KH * ((p + 15) / 16 * 16) * ROW : 0) + size_t(CONVS) * (TAPS - 1) * E * 4; }
    void move(uint8_t* at, bool out, int p, bool whole) { const size_t n = whole ? (p + 15) / 16 * 16 : 0; auto copy = [&](void* g, size_t b) { if (out) q.memcpy(at, g, b); else q.memcpy(g, at, b); at += b; }; for (int i = 0; i < C::LAYERS; i++) if (!kind(i)) for (int k = p - TAPS + 1; k < p; k++) copy(L[i].ring + size_t(k & (xe::RING - 1)) * E, size_t(E) * 4);
        if (n) for (auto& l : L) if (l.c.k) for (int h = 0; h < KH; h++) { const size_t a = size_t(h) * rows; const size_t b = wide(), f = scales(); copy(l.c.k + a * b, n * b); copy(l.c.v + a * b, n * b); copy(l.c.ks + a * f, n * f * 4); copy(l.c.vs + a * f, n * f * 4); } q.wait_and_throw(); }
    Mark* mark(bool whole) { q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) { auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = 0; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "B4AXE%d %s", L[0].kb || L[0].kn && !L[0].heads.w ? 2 : 1, C::signature);  /* 2: with key_balance.hpp */ uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (auto& l : L) if (l.c.k) { q.memset(l.c.ks, 0, size_t(KH) * rows * scales() * 4); q.memset(l.c.vs, 0, size_t(KH) * rows * scales() * 4); } q.wait_and_throw(); pos = cached; }  // for speed tests: the skipped positions are empty
    void trace(int token) { std::vector<float> a(E); body(&token, 1, [&](int i) { q.memcpy(a.data(), X, size_t(E) * 4).wait_and_throw(); double s = 0; for (float x : a) s += x; printf("layer %d: %.4f %.4f %.4f ... %.4f sum %.5f\n", i, a[0], a[1], a[2], a[E - 1], s); }); finish(0, 1); printf("next %d\n", best[0]); fflush(stdout); pos++; }
    void save_profile(const std::string&) { throw std::runtime_error("this model has no experts"); }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    Status status() { return {pos, ctx, ctx, 0, 0, 0, gib(dense_bytes + runtime_bytes), gib(runtime_bytes), gib(dense_bytes), 0, gib(card ? free_vram(q) : free_ram())}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "on " << q.get_device().template get_info<sycl::info::device::name>() << " | context " << ctx << " (KV " << (bits ? "tq" + std::to_string(bits) : std::string("int8")) << ") | " << (card ? "VRAM " : "system RAM ") << gib(dense_bytes + runtime_bytes) << " GiB (runtime " << gib(runtime_bytes) << ", weights " << gib(dense_bytes) << "), free " << gib(card ? free_vram(q) : free_ram()) << " GiB";
        if (bulk_n) s << " | " << bulk_n << " prompt tokens in batches of up to " << cap << " at " << bulk_n / bulk_s << " tok/s";
        if (prof && passes && pos + 512 < ctx) { const int was = pos; for (int n : {1, 4, 8, cap}) { std::vector<int> t(n, 100); laps.clear(); timing = true; for (int i = 0; i < 3; i++) { if (i == 1) laps.clear(); if (n <= W) pass(t.data(), n); else { body(t.data(), n); q.wait_and_throw(); } } timing = false; double all = 0; s << "\n  pass of " << n << ":"; for (auto& [k, x] : laps) { s << " " << k << " " << x * 500 << ","; all += x * 500; }
            const double a = secs(); for (int i = 0; i < 3; i++) { if (n <= W) pass(t.data(), n); else { body(t.data(), n); q.wait_and_throw(); } } s << " together " << all << " ms, without waiting " << (secs() - a) / 3 * 1000 << " ms"; } pos = was; }
        return s.str();
    }
};
} // namespace b4a
