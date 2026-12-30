// Runs Muse-Glimmer 1.5 (30B, dense): 52 layers, of which every fourth sees the whole context and the others its last 2048 tokens. All of it is in VRAM if it fits, or else the
// feed-forward matrices of some layers stay in RAM (spill.hpp); the word
// table stays in RAM. Passes of 1, 4, 8 or 16 tokens are recorded once and replayed; prompts go through the same kernels in batches.
// Drafts with a DFlash2 drafter (draft_flash.hpp) that guesses 15 tokens at once.
#pragma once
#include "draft_flash.hpp"
#include "kernels_muse.hpp"
#include "module_lists.hpp"
#include "cancel.hpp"
#include "spill.hpp"
#include <functional>
#include <sstream>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include "recordings.hpp"

namespace b4a {
namespace ex = sycl::ext::oneapi::experimental;
struct KvPair { const char* name; };
inline const KvPair& find_kv(const std::string& n) { static const KvPair k[] = {{"int8"}, {"tq4"}, {"tq3"}, {"tq2"}}; for (auto& x : k) if (n == x.name) return x; throw std::runtime_error("this model's cache is int8, tq4, tq3 or tq2, not " + n); }  // all but int8: the layers with a window stay int8

template <class C> class Engine {
    static constexpr int E = muse::E, FF = muse::FF, QD = muse::QD, KV = muse::KV, LAYERS = 52, RING = 4096, KEPT = muse::SEEN + 16, W = 16, MOST = 1024; static constexpr float EPS = C::EPS, SCALE = 0.1961161345243454f, CAP = 20.0f;
    using Draft = flash::Sized<E, FF, 32, 8, 5, 5, 2048, false, W>; using Flash = typename Draft::Flash; static constexpr bool window(int l) { return l % 4 != 3; }
    struct Mat { const uint8_t* w = nullptr; uint32_t type = 0; int N = 0, K = 0; };
    struct Layer { Mat q, k, v, gate, out, up, fgate, down; const float *norm = nullptr, *post = nullptr, *ffn_norm = nullptr, *ffn_post = nullptr, *qn = nullptr, *kn = nullptr; muse::Cache c; };
    int bits = 8; sycl::queue q; Gguf file; VramArenas vram; int ctx, rows, cap; bool batched; std::vector<Layer> L; Mat head; const float *out_norm = nullptr, *turns = nullptr;
    std::vector<uint8_t> emb_store; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, runtime_bytes = 0; std::vector<void*> pinned; std::map<uint32_t, const void*> tabs; Spill<E, FF> spill;

    // ---- Loading. Everything is planned first; then the blocks are allocated and filled one after the other.
    struct Want { Slot slot; std::function<void(uint8_t*)> set; std::function<void()> load; };
    std::vector<Want> wants; std::vector<uint8_t> raw; uint8_t* stage = nullptr; size_t stage_size = 0;
    template <class T> T* pin(size_t n) { auto* p = sycl::aligned_alloc_host<T>(4096, n, q); if (!p) throw BudgetError("could not pin " + fmt_gib(n * sizeof(T)) + " of system RAM"); pinned.push_back(p); return p; }
    void want(uint64_t bytes, const std::string& what, uint64_t& sum, std::function<void(uint8_t*)> set, std::function<void()> load = nullptr) { wants.push_back({vram.plan(bytes, what), std::move(set), std::move(load)}); sum += bytes; }
    template <class T> void runtime(T*& p, size_t n) { want(n * sizeof(T), "working memory", runtime_bytes, [&p](uint8_t* a) { p = reinterpret_cast<T*>(a); }); }
    void read(const Tensor& t, uint8_t* to) { constexpr uint64_t S = 8 * MiB; parallel_for(int((t.bytes + S - 1) / S), [&](int i) { file.read(t.offset + i * S, to + i * S, std::min(S, t.bytes - i * S)); }, 8); }
    void send(void* to, const void* from, size_t n) { q.memcpy(to, from, n).wait(); }
    static size_t count(const Tensor& t) { size_t n = 1; for (auto d : t.dims) n *= d; return n; }
    void floats(const float*& p, const std::string& n, size_t many) {
        const Tensor& t = file.at(n); if (t.type != 0 || count(t) != many) throw std::runtime_error(n + ": unexpected shape");
        want(many * 4, n, dense_bytes, [&p](uint8_t* a) { p = reinterpret_cast<float*>(a); }, [this, &p, n] { const Tensor& t = file.at(n); std::vector<uint8_t> b(t.bytes); read(t, b.data()); send(const_cast<float*>(p), b.data(), b.size()); }); }
    void matrix(Mat& m, const std::string& n, int N, int K, Away* away = nullptr, int part = 0) {
        const Tensor& t = file.at(n); if (t.dims.size() < 2 || int(t.dims[0]) != K || int(t.dims[1]) != N || count(t) != size_t(N) * K) throw std::runtime_error(n + ": unexpected shape"); m.type = t.type; m.N = N; m.K = K; size_t bytes = 0;
        if (!with_mfmt(t.type, [&]<MFmt F> { bytes = m_bytes<F>(N, K); })) throw std::runtime_error(n + ": no kernel for its format"); stage_size = std::max(stage_size, bytes);
        auto load = [this, &m, n, bytes, away, part] { const Tensor& t = file.at(n); const size_t rb = t.bytes / m.N; if (raw.size() < t.bytes) raw.resize(t.bytes); read(t, raw.data()); std::memset(stage, 0, bytes); const int U = m.K / 256;
            with_mfmt(m.type, [&]<MFmt F> { parallel_for((m.N + 63) / 64, [&](int g) { for (int r = g * 64; r < std::min(m.N, g * 64 + 64); r++) for (int u = 0; u < U; u++) m_pack<F>(raw.data() + r * rb + u * (rb / U), stage + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }); }); if (away) std::memcpy(away->home + away->at[part], stage, bytes); else send(const_cast<uint8_t*>(m.w), stage, bytes); };
        if (!away) want(bytes, n, dense_bytes, [&m](uint8_t* a) { m.w = a; }, load); else { away->at[part] = away->size; away->type[part] = t.type; away->size += (bytes + 4095) / 4096 * 4096; wants.push_back({{-1, 0}, nullptr, load}); } }
    void table(uint32_t type) {
        if (tabs.count(type)) return; auto v = std::make_shared<std::vector<uint8_t>>(m_table_data(type)); const void*& p = tabs[type]; p = nullptr; if (v->empty()) return; want(v->size(), "a codebook", dense_bytes, [&p](uint8_t* a) { p = a; }, [this, &p, v] { send(const_cast<void*>(p), v->data(), v->size()); }); }
    // k: how many layers' feed-forward matrices stay in RAM.
    void plan(int k) {
        L.assign(LAYERS, {}); wants.clear(); tabs.clear(); dense_bytes = runtime_bytes = 0; spill.v.clear(); for (int l : spread_out(k, LAYERS, [](int) { return true; })) spill.v.push_back({l});
        for (int i = 0; i < LAYERS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + ".";
            matrix(l.q, b + "attn_q.weight", QD, E); matrix(l.k, b + "attn_k.weight", KV, E); matrix(l.v, b + "attn_v.weight", KV, E); matrix(l.gate, b + "attn_gate.weight", QD, E); matrix(l.out, b + "attn_output.weight", E, QD);
            const int j = spill.find(i); auto* away = j < 0 ? nullptr : &spill.v[j]; matrix(l.fgate, b + "ffn_gate.weight", FF, E, away, 0); matrix(l.up, b + "ffn_up.weight", FF, E, away, 1); matrix(l.down, b + "ffn_down.weight", E, FF, away, 2); for (auto* m : {&l.q, &l.k, &l.v, &l.gate, &l.out, &l.fgate, &l.up, &l.down}) table(m->type);
            floats(l.norm, b + "attn_norm.weight", E); floats(l.post, b + "post_attention_norm.weight", E); floats(l.ffn_norm, b + "ffn_norm.weight", E); floats(l.ffn_post, b + "post_ffw_norm.weight", E); floats(l.qn, b + "attn_q_norm.weight", muse::D); floats(l.kn, b + "attn_k_norm.weight", muse::D);
            const size_t n = window(i) ? RING : rows, per = row(i); l.c.mask = window(i) ? RING - 1 : 0x7FFFFFFF; runtime(l.c.k, n * per); runtime(l.c.v, n * per); runtime(l.c.ks, n * muse::KVH); runtime(l.c.vs, n * muse::KVH); }
        matrix(head, "output.weight", C::VOCAB, E); table(head.type); floats(out_norm, "output_norm.weight", E);
        auto t = std::make_shared<std::vector<float>>(muse::turn_table(double(file.floats.at("muse-glimmer.rope.freq_base")))); want(t->size() * 4, "a table", dense_bytes, [this](uint8_t* a) { turns = reinterpret_cast<float*>(a); }, [this, t] { send(const_cast<float*>(turns), t->data(), t->size() * 4); });
        if (k) { spill.places = places_for(int(spill.v.size())); spill.aim = [this](int j, uint8_t* a) { const Away& s = spill.v[j]; Layer& l = L[s.layer]; l.fgate.w = a + s.at[0]; l.up.w = a + s.at[1]; l.down.w = a + s.at[2]; }; want(spill.slot_size() * spill.places, "the place for layers from RAM", dense_bytes, [this](uint8_t* a) { spill.slot = a; for (int j = 0; j < int(spill.v.size()); j++) spill.aim(j, a); }); }
    }
    std::unique_ptr<Flash> fl; std::vector<int> taps; std::vector<uint8_t*> fl_at;
    void fill() {
        vram.commit(); for (auto& w : wants) if (w.set) w.set(vram.ptr(w.slot)); if (!spill.v.empty()) { const uint64_t need = spill.bytes() + stage_size + 3 * GiB, fr = free_ram(); if (need > fr) throw BudgetError("needs " + fmt_gib(need) + " of system RAM for layers that do not fit in VRAM, but only " + fmt_gib(fr) + " is free"); for (auto& s : spill.v) s.home = pin<uint8_t>(s.size); } stage = sycl::malloc_host<uint8_t>(stage_size, q); if (!stage) throw BudgetError("could not pin staging memory");
        try { for (auto& w : wants) if (w.load) w.load(); } catch (...) { sycl::free(stage, q); stage = nullptr; throw; } sycl::free(stage, q); stage = nullptr;
        const Tensor& t = file.at("token_embd.weight"); emb_type = t.type; emb_row = t.bytes / t.dims[1]; emb_store.resize(t.bytes); read(t, emb_store.data()); wants.clear(); raw.clear(); raw.shrink_to_fit();
        if (fl) { fl->load(fl_at.data(), cap, file.str_arrays.at("tokenizer.ggml.tokens"), [&](int id, float* o) { word(id, o); }); taps = fl->layers(); }
    }

    // ---- Working memory, for up to `cap` tokens at a time.
    float *X, *Y, *QF, *GT, *KI, *VI, *QS, *AO, *G, *U, *PARTS_, *LOGIT, *TMP; int8_t* QI; ActM A, TO, AF; int* NEXT; muse::Win* WIN;
    void act(ActM& a, size_t n, int K) { runtime(a.q, n * K); runtime(a.d, n * K / 128); runtime(a.s, n * K / 16); }
    void scratch() {
        const size_t n = size_t(cap); runtime(X, n * E); runtime(Y, n * E); act(A, n, E); act(TO, n, QD); act(AF, n, FF); runtime(QF, n * QD); runtime(GT, n * QD); runtime(KI, n * KV); runtime(VI, n * KV); runtime(QI, n * QD); runtime(QS, n * muse::H); runtime(AO, n * QD); runtime(G, n * FF); runtime(U, n * FF);
        runtime(PARTS_, size_t(64) * muse::PER * 4 * muse::PART); runtime(LOGIT, size_t(W) * C::VOCAB + 16); runtime(TMP, 2 * (C::VOCAB / 1024 + 2)); runtime(NEXT, W); runtime(WIN, 1);
    }

    // ---- One layer for n tokens. The formats and the token count pick the kernels.
    static int env(const char* n, int d) { const char* s = std::getenv(n); return s && *s ? std::atoi(s) : d; }
    static ActM from(ActM a, int t, int K) { return {a.q + size_t(t) * K, a.d + size_t(t) * (K / 128), a.s + size_t(t) * (K / 16)}; }  // from token t on, a multiple of 8
    template <class Fn> void few(int n, Fn&& f) { if (n == 1) f.template operator()<1>(0); else if (n == 4) f.template operator()<4>(0); else for (int t = 0; t < n; t += 8) f.template operator()<8>(t); }
    // How many threads share 16 rows, by width: measured, 2 to 3 units of 256 columns for each thread are best (2 threads instead of 13 took a quarter longer).
    static int split(int K, int N) { return N > 100000 ? mixed_split(K, N) : K == E ? 13 : K == FF ? 26 : 8; }
    void mat(const Mat& m, const ActM& x, int n, float* y) {
        const void* tab = tabs.at(m.type); const int Q = split(m.K, m.N);
        if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == m.type; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; if (n == 16 && m.N <= 100000) mixed_mv16<F>(q, m.w, m.N, m.K, Q, x, y, tab); else if (n <= 8) few(n, [&]<int T>(int t) { mixed_mv<F, T>(q, m.w, m.N, m.K, Q, from(x, t, m.K), y + size_t(t) * m.N, tab); }); else mixed_batch<F>(q, m.w, m.N, m.K, x, n, y, tab); })) throw std::logic_error("no kernel for a matrix"); }
    // Matrices that read the same input. For a few tokens, small ones of one format share a launch.
    void mats(std::vector<std::pair<const Mat*, float*>> v, const ActM& x, int n) {
        if (n > 8 || v[0].first->N == FF) { for (auto& [m, y] : v) mat(*m, x, n, y); return; }
        while (!v.empty()) { std::vector<std::pair<const Mat*, float*>> same, rest; for (auto& p : v) (p.first->type == v[0].first->type ? same : rest).push_back(p); if (same.size() == 1) mat(*same[0].first, x, n, same[0].second);
            else { const Mat& m = *same[0].first; int N = 0; for (auto& p : same) N += p.first->N; const int Q = split(m.K, N); const void* tab = tabs.at(m.type); if (!pick(typename C::Mixed{}, [&](auto f) { return uint32_t(MTr<decltype(f)::F>::type) == m.type; }, [&](auto f) { constexpr MFmt F = decltype(f)::F; few(n, [&]<int T>(int t) { std::array<MvPart, 4> a{}; for (size_t i = 0; i < same.size(); i++) a[i] = {same[i].first->w, same[i].first->N, same[i].second + size_t(t) * same[i].first->N}; mixed_mvs<F, T, 4>(q, a, m.K, Q, from(x, t, m.K), tab); }); })) throw std::logic_error("no kernel for a matrix"); }
            v = rest; } }
    template <int BITS> void look(const Layer& l, int n, bool w) {
        const float* where = w ? turns : nullptr;  // the layers that see the whole context have no positions
         muse::keep<BITS>(q, n, KI, VI, l.kn, where, EPS, l.c, WIN); muse::ask<BITS != 8>(q, n, QF, l.qn, where, EPS, QI, QS, WIN); lap("keys");
        if (n > W) muse::attend<1, BITS>(q, n, 1, w, QI, QS, l.c, AO, nullptr, WIN); else { const int C_ = w ? 1 : std::max(1, SPREAD / n); muse::attend<8, BITS>(q, n, C_, w, QI, QS, l.c, AO, PARTS_, WIN); if (C_ > 1) muse::join(q, n, C_, PARTS_, AO); } if constexpr (BITS != 8) tq_unmix<8>(q, size_t(n) * muse::H, AO); lap(w ? "attention, window" : "attention, full");
    }
    const int SPREAD = std::clamp(env("B4A_SPREAD", 16), 1, 64);  // work-groups that share one group of heads in the layers without a window
    void layer(int i, int n) { front(i, n); if (const int j = spill.find(i); j >= 0) { spill.bring_now(q, j); lap("copies from RAM"); } half(i, n); }
    void front(int i, int n) {  // up to the feed-forward half, whose input is then in A
        const Layer& l = L[i]; muse::add_norm(q, n, X, i ? Y : nullptr, i ? L[i - 1].ffn_post : nullptr, l.norm, EPS, A, nullptr); lap("norms"); if (fl) for (size_t k = 0; k < taps.size(); k++) if (taps[k] == i) { fl->tap(int(k), X, n, 0); lap("drafter's view"); }
        mats({{&l.q, QF}, {&l.k, KI}, {&l.v, VI}, {&l.gate, GT}}, A, n); lap("matrices, attention"); switch (window(i) ? 8 : bits) { case 4: look<4>(l, n, false); break; case 3: look<3>(l, n, false); break; case 2: look<2>(l, n, false); break; default: look<8>(l, n, window(i)); }
        { const float *a = AO, *g = GT; mixed_input<QD>(q, n, TO, [=](const sycl::sub_group& sg, size_t j) { return blk1(sg, a + j) * sigmoid(blk1(sg, g + j)); }); } lap("gate"); mat(l.out, TO, n, Y); lap("matrices, attention");
        muse::add_norm(q, n, X, Y, l.post, l.ffn_norm, EPS, A, nullptr); lap("norms");
    }
    void half(int i, int n) { const Layer& l = L[i];
        mats({{&l.fgate, G}, {&l.up, U}}, A, n); lap("matrices, up"); { const float *g = G, *u = U; mixed_input<FF>(q, n, AF, [=](const sycl::sub_group& sg, size_t j) { return silu(blk1(sg, g + j)) * blk1(sg, u + j); }); } lap("gate"); mat(l.down, AF, n, Y); lap("matrices, down");
    }
    void scores(const ActM& x, int n) { mat(head, x, n == 1 ? 1 : W, LOGIT);  // many rows: 16 tokens with one thread for each 16 rows take 4 ms, 8 with two threads 10
        float* l = LOGIT; q.parallel_for(sycl::range<1>(size_t(n) * C::VOCAB), [=](sycl::id<1> i) { l[i] = CAP * sycl::tanh(l[i] * (SCALE / CAP)); }); }
    void body(int n, bool final, const std::function<void(int)>& after = nullptr) { for (int i = 0; i < LAYERS; i++) { layer(i, n); if (after) after(i); } if (final) last(n); }
    void last(int n) { muse::add_norm(q, n, X, Y, L[LAYERS - 1].ffn_post, out_norm, EPS, A, nullptr); lap("norms"); scores(A, n); for (int t = 0; t < n; t++) argmax(q, LOGIT + size_t(t) * C::VOCAB, C::VOCAB, TMP, NEXT + t); lap("head"); }

    // ---- Passes.
    using Graph = ex::command_graph<ex::graph_state::executable>; std::vector<std::unique_ptr<Graph>> graphs[W + 1];  // of each size: one recording, or with layers in RAM two for each of them and one for the rest
    double record_s = 0; int passes[W + 1] = {}; static constexpr int SLOTS = 8; Age age[W + 1]; int renewed = 0;  // see recordings.hpp
    float *host_x = nullptr, *host_logits = nullptr, *bulk_x = nullptr; muse::Win* host_win = nullptr; int* host_next = nullptr; int turn = 0, pos = 0, last_next = 0, proposed = 0, by_hint = 0; const float* given = nullptr;
    uint64_t bulk_n = 0; double bulk_s = 0, lap_t = 0; bool prof = std::getenv("B4A_PROF") != nullptr, timing = false; std::map<std::string, double> laps;
    static double secs() { return Model::secs(); }
    void lap(const char* name) { if (!timing) return; q.wait_and_throw(); const double t = secs(); laps[name] += t - lap_t; lap_t = t; }
    void word(int id, float* o) const { if (id < 0 || id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); any_row(emb_type, emb_store.data() + size_t(id) * emb_row, E, o); }
    void embed(int id, float* o) const { if (id < 0) std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); else word(id, o); double s = 0; for (int i = 0; i < E; i++) s += double(o[i]) * o[i]; const float f = float(1 / std::sqrt(s / E + EPS)); for (int i = 0; i < E; i++) o[i] *= f; }
    template <class Fn> std::unique_ptr<Graph> record(Fn&& f) { ex::command_graph g{q.get_context(), q.get_device()}; g.begin_recording(q); try { f(); } catch (...) { g.end_recording(q); throw; } g.end_recording(q); return std::make_unique<Graph>(g.finalize()); }
    void run(int T) { auto& g = graphs[T]; if (spill.v.empty()) q.ext_oneapi_graph(*g[0]); else spill.pass(T, A, Y, [&](int j) { q.ext_oneapi_graph(*g[2 * j]); }, [&](int j, const sycl::event& e) { return q.ext_oneapi_graph(*g[2 * j + 1], e); }); }
    static int size_for(int n) { return n == 1 ? 1 : n <= 4 ? 4 : n <= 8 ? 8 : 16; }
    // n tokens, filled up to a size we have a recording for. The extra rows are overwritten by the next pass.
    void pass(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const int T = size_for(n), s = ++turn % SLOTS; if (!s) q.wait_and_throw(); if (age[T].over()) { q.wait_and_throw(); graphs[T].clear(); renewed++; } if (graphs[T].empty()) { age[T].fresh(); const double a = secs(); q.wait_and_throw(); int from = 0; for (auto& s : spill.v) { graphs[T].push_back(record([&] { for (int i = from; i < s.layer; i++) { front(i, T); half(i, T); } front(s.layer, T); })); spill.aim_for(T, int(&s - &spill.v[0])); graphs[T].push_back(record([&] { half(s.layer, T); })); from = s.layer + 1; } graphs[T].push_back(record([&] { for (int i = from; i < LAYERS; i++) { front(i, T); half(i, T); } last(T); })); record_s += secs() - a; }
        float* x = host_x + size_t(s) * W * E; for (int i = 0; i < T; i++) embed(t[std::min(i, n - 1)], x + size_t(i) * E); host_win[s].pos = pos; q.memcpy(X, x, size_t(T) * E * 4); q.memcpy(WIN, host_win + s, sizeof(muse::Win)); run(T); passes[T]++; age[T].ran();
    }
    void kept(int n) { if (fl) fl->inject(n, pos, pos); pos += n; }  // the first n tokens of the last pass were right: the drafter sees them too
    void bulk(const int* t, int n) {
        if (pos + n > ctx) throw std::runtime_error("the context is full"); const double a = secs();
        for (int i = 0; i < n;) { const int k = std::min(cap, n - i); q.wait_and_throw(); parallel_for(k, [&](int j) { embed(t[i + j], bulk_x + size_t(j) * E); }, 8); host_win[0].pos = pos; q.memcpy(X, bulk_x, size_t(k) * E * 4); q.memcpy(WIN, host_win, sizeof(muse::Win)).wait_and_throw(); lap_t = secs(); timing = prof;
            // One layer ahead of the card, so that it never waits and a cancelled request stops soon.
            sycl::event e[2]; body(k, false, [&](int l) { if (timing) return; e[l & 1].wait_and_throw(); e[l & 1] = q.ext_oneapi_submit_barrier(); may_stop(); }); if (fl) lap("drafter's view"); timing = false; kept(k); q.wait_and_throw(); i += k; }
        bulk_n += n; bulk_s += secs() - a;
    }

public:
    Engine(sycl::queue qq, const std::string& path, const LoadOptions& o, int context, int, double, const KvPair& kv, bool, int batch) : bits(std::string(kv.name) == "int8" ? 8 : kv.name[2] - '0'), q(qq), file(path), vram(qq, o.reserve, o.limit), ctx((context + 15) / 16 * 16), rows((ctx + 64 + 63) / 64 * 64), cap(std::clamp(batch / 32 * 32, W, MOST)), batched(batch >= 32) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); check_device(q.get_device()); if (!o.mtp.empty()) fl = std::make_unique<Flash>(q, o.mtp);
        const auto empty = vram.snapshot(); const char* sp = std::getenv("B4A_SPILL"); const int least = sp && *sp ? std::clamp(std::atoi(sp), 0, LAYERS) : 0;  // B4A_SPILL=N: at least N layers' feed-forward halves in RAM, for tests
        for (int k = least;; k = std::max(k + 1, 2)) try { vram.restore(empty); plan(k); if (int(spill.v.size()) < k) throw BudgetError("does not fit in the " + fmt_gib(vram.budget()) + " VRAM budget, even with the feed-forward halves of all layers that can be moved in system RAM: use a smaller context, or a smaller --kv (tq4, tq3, tq2)"); scratch(); if (fl) { const auto sizes = fl->parts(cap); fl_at.resize(sizes.size()); for (size_t i = 0; i < sizes.size(); i++) want(sizes[i], "the drafter", dense_bytes, [this, i](uint8_t* a) { fl_at[i] = a; }); } break; } catch (FitError&) { if (k == LAYERS) throw BudgetError("does not fit in VRAM: use a smaller context, or a smaller --kv (tq4, tq3, tq2)"); }
        try { fill(); host_x = pin<float>(size_t(SLOTS) * W * E); host_win = pin<muse::Win>(SLOTS); host_logits = pin<float>(size_t(W) * C::VOCAB); host_next = pin<int>(W); bulk_x = pin<float>(size_t(cap) * E); spill.begin(q); reset(); } catch (...) { release(); throw; }
    }
    ~Engine() { try { q.wait(); } catch (...) {} release(); }
    void release() { spill.end(); for (void* p : pinned) sycl::free(p, q); pinned.clear(); }
    void reset() { q.wait_and_throw(); pos = last_next = proposed = resting = tried = 0; won = spent = 0; if (fl) fl->clear(); }
    int eval(const int* t, int n, float* logits) {
        int i = 0, k = 0; while (batched && n - i > 32) { k = std::min(cap, (n - i - 1) / 32 * 32); bulk(t + i, k); i += k; } const double a = secs(); for (; i < n; i += k) { k = std::min<int>(W, n - i); pass(t + i, k); kept(k); }
        if (logits) q.memcpy(host_logits, LOGIT + size_t(k - 1) * C::VOCAB, size_t(C::VOCAB) * 4); q.memcpy(host_next, NEXT + k - 1, 4).wait_and_throw(); if (logits) std::memcpy(logits, host_logits, size_t(C::VOCAB) * 4); if (n == 1) took(0, secs() - a); return last_next = *host_next;
    }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); bulk(t, n); }
    void feed(const int* t, int n, const float* r, const int*, int) { if (n < 1 || !r) throw std::logic_error("feed: bad batch"); given = r; try { if (n >= 32 && n % 32 == 0) bulk(t, n); else for (int i = 0; i < n; i += W) { const int k = std::min<int>(W, n - i); pass(t + i, k); kept(k); } } catch (...) { given = nullptr; throw; } given = nullptr; }

    // Drafting: the drafter always guesses 15 tokens, and says how sure it is of each. 0, 3, 7 or all of them are then checked in one pass: what promises the most tokens a
    // second by the times measured so far. Its confidence is corrected by how often guesses that sure were right of late. Where drafting does not pay at all it rests.
    static constexpr int SIZES[4] = {0, 3, 7, 15}, BINS = 10; double cost[4] = {0.067, 0.068, 0.073, 0.087}, guess_s = 0.015, guess_all = 0, hit[BINS] = {}, seen[BINS] = {}, won = 0, spent = 0; float sure[W] = {}; int resting = 0, tried = 0, rounds[W] = {}, guessed = 0, fresh[4] = {}, chosen[4] = {};
    static int kind(int size) { return size > 7 ? 3 : size > 3 ? 2 : size > 0 ? 1 : 0; }
    static int bin(float p) { return std::clamp(int(p * BINS), 0, BINS - 1); }
    double chance(float p) const { const int b = bin(p); return (hit[b] + 4 * p) / (seen[b] + 4); }
    void took(int size, double s) { const int k = kind(size); if (fresh[k]++) cost[k] += (s - cost[k]) * (fresh[k] < 4 ? 0.5 : 0.1);  }  // the first pass of a size also records it
    void learn(int n, int size) {  // n of the `size` guesses checked were right
        rounds[n]++; chosen[kind(size)]++; for (int i = 1; i <= std::min(n + 1, size); i++) { const int b = bin(sure[i]); hit[b] = hit[b] * 0.99 + (i <= n); seen[b] = seen[b] * 0.99 + 1; }
        won = won * 0.95 + n + 1; spent = spent * 0.95 + cost[kind(size)] + guess_s; if (++tried >= 12 && won / spent < 1 / cost[0]) { resting = 32; tried = 6; won = spent = 0; }  // after the rest, six rounds decide
    }
    int guesses(int size) { const int most = std::min({size, W - 1, ctx - pos - 1}); return !fl || pos < 1 || most < 3 || resting > 0 ? 0 : most; }
    int worth(int most) const {
        static const int always = env("B4A_GUESSES", 0); if (always) return std::min(always, most); double top = 0, all = 1, run = 1; int best = 0, i = 0;
        for (int k = 0; k < 4 && SIZES[k] <= most; k++) { while (i < SIZES[k]) all += run *= chance(sure[++i]); const double v = all / (cost[k] + guess_s); if (v > top) top = v, best = SIZES[k]; } return best;
    }
    int think(int token, int most, int* t) {  // returns how many of the guesses to check
        const double a = secs(); int g[W]; fl->guess(token, pos, pos, C::VOCAB, [&](int id, float* o) { word(id, o); }, [&](const float* x) -> const float* { mixed_input<E>(q, W, A, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, x + i); }); scores(A, W); return LOGIT; }, g);
        std::copy(fl->sure, fl->sure + W, sure); const double s = secs() - a; guess_all += s; if (guessed++) guess_s += (s - guess_s) * 0.1; const int size = worth(most); std::copy(g, g + size, t + 1); return size;
    }
    // Guesses that come from outside, for the next draft() or propose(): see echo.hpp. Returns how many of them that will check.
    int hints[W], hint_n = 0;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int next_guesses(int token, int size, int* t) { by_hint = std::exchange(hint_n, 0); size = by_hint ? by_hint : guesses(size); t[0] = token; if (by_hint) std::copy(hints, hints + size, t + 1); else if (size) { size = think(token, size, t); if (!size) learn(0, 0); } else if (resting) resting--; return size; }
    int draft(int token, int size, int* out) {
        int t[W]; size = next_guesses(token, size, t); if (!size) { out[0] = eval(&token, 1, nullptr); return 1; } const double a = secs(); pass(t, size + 1); q.memcpy(host_next, NEXT, size_t(size + 1) * 4).wait_and_throw(); took(size, secs() - a);
        int n = 0; while (n < size && host_next[n] == t[n + 1]) n++; kept(n + 1); if (!by_hint) learn(n, size); std::copy(host_next, host_next + n + 1, out); last_next = out[n]; return n + 1;
    }
    int propose(int token, int size, int* t, const float** logits) { size = next_guesses(token, size, t); const double a = secs(); pass(t, size + 1); q.memcpy(host_logits, LOGIT, size_t(size + 1) * C::VOCAB * 4).wait_and_throw(); took(size, secs() - a); proposed = size + 1; *logits = host_logits; return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); if (proposed > 1 && !by_hint) learn(n - 1, proposed - 1); kept(n); proposed = 0; }

    // ---- Checkpoints. They hold what is overwritten as the conversation goes on: the rows of the layers with a window. The drafter has its window back after 2048 tokens.
    struct MarkTop { int pos, last; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t row(int i) const { return size_t(KV) * (window(i) ? 8 : bits) / 8; }  // bytes of one position's keys in layer i, or of its values
    size_t row_bytes(int i) const { return 2 * row(i) + 4 * muse::KVH; }
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); }
    size_t mark_bytes(bool whole, int p) const { size_t n = 0; for (int i = 0; i < LAYERS; i++) if (window(i)) n += size_t(KEPT) * row_bytes(i); else if (whole) n += size_t((p + 15) / 16 * 16) * row_bytes(i); return n; }
    void move(uint8_t* at, bool out, int p, bool whole) {
        auto copy = [&](void* g, size_t n) { if (out) q.memcpy(at, g, n); else q.memcpy(g, at, n); at += n; };
        for (int i = 0; i < LAYERS; i++) { const auto& c = L[i].c; const size_t row = this->row(i); auto span = [&](int a, int n) { copy(c.k + size_t(a) * row, size_t(n) * row); copy(c.v + size_t(a) * row, size_t(n) * row); copy(c.ks + size_t(a) * muse::KVH, size_t(n) * muse::KVH * 2); copy(c.vs + size_t(a) * muse::KVH, size_t(n) * muse::KVH * 2); };
            if (window(i)) { const int a = (std::max(0, p - muse::SEEN) / 16 * 16) & (RING - 1), n = std::min<int>(KEPT, RING - a); span(a, n); if (n < KEPT) span(0, KEPT - n); } else if (whole && p) span(0, (p + 15) / 16 * 16); }
        q.wait_and_throw();
    }
    Mark* mark(bool whole) { q.wait_and_throw(); auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); move(k->data.get(), true, pos, whole); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) {
        auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); q.wait_and_throw(); move(k.data.get(), false, k.pos, k.whole); pos = k.pos; last_next = k.last; proposed = 0; if (fl) fl->back(pos); }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), fclose); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "%s %s", bits == 8 ? "B4AMUS1" : bits == 4 ? "B4AMUST" : bits == 3 ? "B4AMUS3" : "B4AMUS2", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); if (fl) fl->clear(pos); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); q.wait_and_throw(); for (int i = 0; i < LAYERS; i++) { const size_t n = size_t(window(i) ? RING : rows) * muse::KVH * 2; q.memset(L[i].c.ks, 0, n); q.memset(L[i].c.vs, 0, n); } q.wait_and_throw(); pos = cached; if (fl) fl->clear(pos); }
    // With REF_DUMP set to a file: every layer's output for the tokens in REF_IDS, as the reference program writes them, then the scores.
    void trace(int token) {
        auto one = [&](const int* t, int n, FILE* o) { host_win[0].pos = pos; for (int i = 0; i < n; i++) embed(t[i], host_x + size_t(i) * E); q.memcpy(X, host_x, size_t(n) * E * 4); q.memcpy(WIN, host_win, sizeof(muse::Win)); std::vector<float> a; auto put = [&](const std::string& s, const float* p, size_t k) { a.resize(k); q.memcpy(a.data(), p, k * 4).wait_and_throw(); if (o) { const int c = int(k); fwrite(s.c_str(), 1, s.size() + 1, o); fwrite(&c, 4, 1, o); fwrite(a.data(), 4, k, o); } };
            body(n, true, [&](int l) { put("heads-" + std::to_string(l), AO, size_t(n) * QD); put("ffn_inp-" + std::to_string(l), X, size_t(n) * E); if (!o) { double s = 0; for (float x : a) s += x; printf("ffn_inp-%d %.4f %.4f %.4f sum %.4f\n", l, a[0], a[1], a[2], s); } }); put("logits", LOGIT, size_t(n) * C::VOCAB); int nx; q.memcpy(&nx, NEXT + n - 1, 4).wait_and_throw(); printf("next %d\n", nx); fflush(stdout); kept(n); };
        const char *f = std::getenv("REF_DUMP"), *ids = std::getenv("REF_IDS"); if (!f || !ids) { one(&token, 1, nullptr); return; } std::vector<int> t; std::istringstream in(ids); for (std::string s; std::getline(in, s, ',');) t.push_back(std::stoi(s)); const int step = env("REF_STEP", W); reset(); std::unique_ptr<FILE, int (*)(FILE*)> o(fopen(f, "wb"), fclose); if (!o) return;
        for (size_t i = 0, k; i < t.size(); i += k) { k = i + step <= t.size() ? step : 1; one(&t[i], int(k), o.get()); } if (fl) { int g[W]; think(last_next = env("REF_NEXT", 0), W - 1, g); printf("guesses after %d:", g[0]); for (int i = 1; i < W; i++) printf(" %d", g[i]); printf("\n"); fflush(stdout); }
    }
    void save_profile(const std::string&) { throw std::runtime_error("this model has no experts to count"); }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    Status status() { return {pos, ctx, ctx, 0, 0, 0, gib(vram.planned()), gib(runtime_bytes), gib(dense_bytes), 0, gib(free_vram(q))}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "context " << ctx << " (all in VRAM, KV " << (bits == 8 ? "int8" : bits == 4 ? "tq4" : bits == 3 ? "tq3" : "tq2") << ") | VRAM " << gib(vram.planned()) << " GiB (runtime " << gib(runtime_bytes) << ", weights " << gib(dense_bytes) << "), free " << gib(free_vram(q)) << " GiB" << vram.moved() << spill.about() << " | recording " << record_s << " s, " << renewed << " made anew";
        if (bulk_n) { s << " | " << bulk_n << " prompt tokens in batches of " << cap << " at " << double(bulk_n) / bulk_s << " tok/s"; for (auto& [k, t] : laps) s << "\n    " << k << ": " << t * 1e6 / double(bulk_n) << " us per token"; }
        int all = 0, good = 0; for (int i = 0; i < W; i++) all += rounds[i], good += i * rounds[i]; if (all) { s << " | " << all << " drafts, " << double(good) / all << " right on average (by number right:"; for (int i = 0; i < W; i++) s << " " << rounds[i]; s << "), guessing " << guess_all * 1000 / std::max(1, guessed) << " ms each | checked 0, 3, 7, 15 guesses: " << chosen[0] << " " << chosen[1] << " " << chosen[2] << " " << chosen[3]; }
        s << " | ms per pass of 1, 4, 8, 16:"; for (double c : cost) s << " " << c * 1000; if (prof) for (int T : {1, 4, 8, 16}) if (passes[T]) s << parts(T); return s.str();
    }
    // With B4A_PROF set: a pass of T tokens, kernel by kernel, with a wait after each. Spoils the conversation.
    std::string parts(int T) {
        std::ostringstream s; s.precision(2); s << std::fixed << "\n  pass of " << T << ":"; auto old = laps; q.wait_and_throw(); for (int i = 0; i < 3; i++) { if (i < 2) laps.clear(); lap_t = secs(); timing = true; body(T, true); timing = false; }
        double all = 0; for (auto& [k, t] : laps) { s << " " << k << " " << t * 500 << ","; all += t * 500; } const double a = secs(); for (int i = 0; i < 5; i++) run(T); q.wait_and_throw(); s << " together " << all << " ms, recorded " << (secs() - a) * 200 << " ms"; laps = old; return s.str(); }
};
} // namespace b4a
