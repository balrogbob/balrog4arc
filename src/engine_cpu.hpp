// Runs small dense models of the Qwen2 kind (VibeThinker-3B) and Qwen3 on the processor. No graphics code, no SYCL: only gguf.hpp, the decoders and the cpu_*.hpp
// files, so that it can be used in other programs too. Matrices: Q4_K, Q5_K, Q6_K, Q8_0 and the others of cpu_kernels.hpp. The cache is int8, with a scale for 32 values.
#pragma once
#include "cancel.hpp"
#include "cpu_attend.hpp"
#include "cpu_experts.hpp"
#include "dense_formats.hpp"
#include "gguf.hpp"
#include "key_balance.hpp"
#include <array>
#include <memory>
#include <sstream>

namespace b4a {
#ifdef B4A_CPU  // otherwise arena.hpp and xe_parts.hpp have them
constexpr uint64_t MiB = 1ull << 20, GiB = 1ull << 30;
struct BudgetError : std::runtime_error { using std::runtime_error::runtime_error; };
inline double gib(uint64_t b) { return double(b) / double(GiB); }
inline std::string fmt_gib(uint64_t b) { char s[32]; snprintf(s, sizeof s, "%.2f GiB", gib(b)); return s; }
#endif

namespace cpu {
inline uint64_t ram_free() {
#ifdef _WIN32
    MEMORYSTATUSEX m{}; m.dwLength = sizeof m; GlobalMemoryStatusEx(&m); return std::min(m.ullAvailPhys, m.ullAvailPageFile);
#else
    return uint64_t(sysconf(_SC_AVPHYS_PAGES)) * uint64_t(sysconf(_SC_PAGESIZE));
#endif
}
inline std::string name() { int v[12] = {}; for (int i = 0; i < 3; i++) __cpuidex(v + 4 * i, int(0x80000002u) + i, 0); std::string s(reinterpret_cast<const char*>(v), strnlen(reinterpret_cast<const char*>(v), 48)); while (!s.empty() && s.back() == ' ') s.pop_back(); return s.empty() ? "the processor" : s; }
struct Freed { void operator()(void* p) const { _mm_free(p); } };
template <class T> using Block = std::unique_ptr<T[], Freed>;
template <class T> Block<T> block(size_t n) { T* p = static_cast<T*>(_mm_malloc(n * sizeof(T) + 64, 64)); if (!p) throw BudgetError("Windows refused " + fmt_gib(n * sizeof(T)) + " of system RAM"); return Block<T>(p); }
} // namespace cpu

template <class C> class Engine {
    static constexpr int E = C::EMBD, FF = C::FF, H = C::HEADS, KH = C::KV_HEADS, HD = C::HEAD_DIM, W = 8, PARTS = HD / 32, MOST = 256, ROW = 2 * HD + 2 * 4 * PARTS, GROUP = 4, SPAN = 32;  // W: most tokens in a pass that predicts after each of them. GROUP: tokens that share one reading of the weights. SPAN: inputs to a rounding scale
    static_assert(E % 256 == 0 && FF % 256 == 0 && H * HD % 256 == 0 && HD % 32 == 0);
    struct Mat { cpu::Block<uint8_t> w; uint32_t type = 0; int R = 0, K = 0; };
    struct Layer { Mat q, k, v, o, gate, up, down; std::vector<float> an, fn, qn, kn, qb, kb, vb, qt, kt; cpu::Block<int8_t> ck, cv; cpu::Block<float> ks, vs; };
    struct In { cpu::Block<int8_t> q; cpu::Block<float> d, s; int K = 0; cpu::Act at(int t) const { return {&q[size_t(t) * K], &d[size_t(t) * K / 32], &s[size_t(t) * K / 32]}; } };  // rounded inputs of a matrix
    Gguf file; int ctx, rows, cap; std::unique_ptr<cpu::Pool> pool; std::vector<Layer> L; Mat head; std::vector<float> out_norm; std::vector<uint8_t> emb; uint32_t emb_type = 0; size_t emb_row = 0; uint64_t dense_bytes = 0, runtime_bytes = 0;
    cpu::Block<float> X, Q, K_, V, AO, G, U, turns, logits_; In in_e, wide, mid; int pos = 0, last_next = 0, proposed = 0, bulk_n = 0; double bulk_s = 0; const float* given = nullptr; int best[W] = {}, hints[W] = {}, hint_n = 0;
    static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

    // ---- Loading
    std::vector<uint8_t> raw(const std::string& n) { const Tensor& t = file.at(n); std::vector<uint8_t> r(t.bytes); constexpr uint64_t S = 8 * MiB; for (uint64_t a = 0; a < t.bytes; a += S) file.read(t.offset + a, r.data() + a, std::min(S, t.bytes - a)); return r; }
    std::vector<float> floats(const std::string& n, size_t count) { const Tensor& t = file.at(n); if (t.type != 0 || t.bytes != count * 4) throw std::runtime_error(n + ": unexpected shape"); auto r = raw(n); std::vector<float> f(count); std::memcpy(f.data(), r.data(), r.size()); return f; }
    Mat matrix(const std::string& n, int R, int K) {
        const Tensor& t = file.at(n); const size_t rb = cpu::row_size(t.type, K); if (t.dims.size() != 2 || int(t.dims[0]) != K || int(t.dims[1]) != R || !rb || cpu::scale_span(t.type) != SPAN || rb * R != t.bytes || R % 16) throw std::runtime_error(n + ": the processor has no kernel for its format or shape");
        const size_t mine = cpu::packed_row(t.type, K); Mat m; m.type = t.type; m.R = R; m.K = K; m.w = cpu::block<uint8_t>(mine * R); dense_bytes += mine * R; const auto r = raw(n); std::atomic<bool> ok{true};
        pool->run((R + 255) / 256, [&](int g) { const int a = g * 256; if (!cpu::pack(t.type, r.data() + a * rb, &m.w[a * mine], std::min(256, R - a), K)) ok = false; }); if (!ok) throw std::runtime_error(n + ": the processor has no kernel for its format"); return m;
    }
    template <class T> cpu::Block<T> take(size_t n) { runtime_bytes += n * sizeof(T); return cpu::block<T>(n); }
    In inputs(int K) { In i; i.K = K; i.q = take<int8_t>(size_t(cap) * K); i.d = take<float>(size_t(cap) * K / 32); i.s = take<float>(size_t(cap) * K / 32); return i; }
    void load() {
        auto ask = [&](const char* k, int64_t v) { if (file.arch_int(k, -1) != v) throw std::runtime_error(file.path + ": " + k + " is not " + std::to_string(v)); }; ask("block_count", C::LAYERS); ask("embedding_length", E); ask("feed_forward_length", FF); ask("attention.head_count", H); ask("attention.head_count_kv", KH);
        const uint64_t cache = uint64_t(C::LAYERS) * KH * rows * ROW, need = file.file_size + cache + 100 * MiB, have = cpu::ram_free(); if (need + 2 * GiB > have) throw BudgetError("this model needs " + fmt_gib(need) + " of system RAM, and only " + fmt_gib(have > 2 * GiB ? have - 2 * GiB : 0) + " can be used");
        pool->awake(true); L.resize(C::LAYERS); for (int i = 0; i < C::LAYERS; i++) { Layer& l = L[i]; const std::string b = "blk." + std::to_string(i) + "."; const size_t n = size_t(KH) * rows;
            l.q = matrix(b + "attn_q.weight", H * HD, E); l.k = matrix(b + "attn_k.weight", KH * HD, E); l.v = matrix(b + "attn_v.weight", KH * HD, E); l.o = matrix(b + "attn_output.weight", E, H * HD); l.gate = matrix(b + "ffn_gate.weight", FF, E); l.up = matrix(b + "ffn_up.weight", FF, E); l.down = matrix(b + "ffn_down.weight", E, FF);
            l.an = floats(b + "attn_norm.weight", E); l.fn = floats(b + "ffn_norm.weight", E); if (file.has(b + "attn_q_norm.weight")) { l.qn = floats(b + "attn_q_norm.weight", HD); l.kn = floats(b + "attn_k_norm.weight", HD); balance_keys(l.qn, l.kn); } else { l.qb = floats(b + "attn_q.bias", H * HD); l.kb = floats(b + "attn_k.bias", KH * HD); balance_biases(l.qb, l.kb, H, KH, HD, l.qt, l.kt); l.vb = floats(b + "attn_v.bias", KH * HD); }
            l.ck = take<int8_t>(n * HD); l.cv = take<int8_t>(n * HD); l.ks = take<float>(n * PARTS); l.vs = take<float>(n * PARTS); }
        const std::string e = "token_embd.weight"; head = matrix(file.has("output.weight") ? "output.weight" : e, C::VOCAB, E); out_norm = floats("output_norm.weight", E); emb = raw(e); emb_type = file.at(e).type; emb_row = emb.size() / C::VOCAB; dense_bytes += emb.size();
        if (emb_type != 8 && (emb_type < 12 || emb_type > 14)) throw std::runtime_error(e + ": its format is not supported on the processor"); const size_t n = cap; X = take<float>(n * E); Q = take<float>(n * H * HD); K_ = take<float>(n * KH * HD); V = take<float>(n * KH * HD); AO = take<float>(n * H * HD); G = take<float>(n * FF); U = take<float>(n * FF); logits_ = take<float>(size_t(W) * C::VOCAB);
        in_e = inputs(E); wide = inputs(H * HD); mid = inputs(FF); turns = take<float>(size_t(rows) * HD); for (int p = 0; p < rows; p++) for (int i = 0; i < HD / 2; i++) { const double a = p * std::pow(double(C::ROPE_BASE), -2.0 * i / HD); turns[size_t(p) * HD + i] = float(std::cos(a)); turns[size_t(p) * HD + HD / 2 + i] = float(std::sin(a)); }
        pool->awake(false);
    }

    // ---- Running
    void embed(int id, float* o) const {
        if (id < 0) { std::memcpy(o, given + size_t(-1 - id) * E, size_t(E) * 4); return; } if (id >= C::VOCAB) throw std::runtime_error("token " + std::to_string(id) + " is outside the vocabulary"); int w[E]; double s[E / 16], m[E / 16]; const uint8_t* p = emb.data() + size_t(id) * emb_row;
        if (emb_type == 8) decode_row<DFmt::Q8_0>(p, E, w, s, m); else if (emb_type == 12) decode_row<DFmt::Q4_K>(p, E, w, s, m); else if (emb_type == 13) decode_row<DFmt::Q5_K>(p, E, w, s, m); else decode_row<DFmt::Q6_K>(p, E, w, s, m); for (int i = 0; i < E; i++) o[i] = float(s[i / 16] * w[i] - m[i / 16]);
    }
    struct Job { const Mat* m; const In* x; float* y; const float* bias; };
    // y = matrix * x for N tokens and several matrices at once, in pieces of some rows and GROUP tokens.
    template <size_t M> void times(const std::array<Job, M>& j, int N) {
        constexpr int PIECE = 128; int first[M + 1] = {}; for (size_t i = 0; i < M; i++) first[i + 1] = first[i] + (j[i].m->R + PIECE - 1) / PIECE; const int T = (N + GROUP - 1) / GROUP;
        pool->run(first[M] * T, [&](int n) { const int g = n / T, t0 = n % T * GROUP, k = std::min(GROUP, N - t0); size_t i = 0; while (g >= first[i + 1]) i++; const Job& a = j[i]; const int r0 = (g - first[i]) * PIECE, r1 = std::min(a.m->R, r0 + PIECE); cpu::Act in[GROUP]; float* to[GROUP]; for (int t = 0; t < k; t++) { in[t] = a.x->at(t0 + t); to[t] = a.y + size_t(t0 + t) * a.m->R; }
            cpu::mul(a.m->type, a.m->w.get(), a.m->K, r0, r1, in, k, to); if (a.bias) for (int t = 0; t < k; t++) for (int r = r0; r < r1; r++) to[t][r] += a.bias[r]; });
    }
    void body(const int* t, int N, void (*after)(Engine&, int) = nullptr) {
        if (pos + N > ctx) throw std::runtime_error("the context is full (" + std::to_string(ctx) + " tokens)"); for (int i = 0; i < N; i++) if (t[i] >= C::VOCAB) throw std::runtime_error("token " + std::to_string(t[i]) + " is outside the vocabulary");
        struct Up { cpu::Pool& p; Up(cpu::Pool& x) : p(x) { p.awake(true); } ~Up() { p.awake(false); } } up(*pool); pool->run(N, [&](int i) { embed(t[i], &X[size_t(i) * E]); });
        for (int i = 0; i < C::LAYERS; i++) { Layer& l = L[i]; auto normed = [&](const std::vector<float>& w) { pool->run(N, [&](int n) { alignas(32) float y[E]; cpu::rms_norm(&X[size_t(n) * E], w.data(), C::EPS, E, y); cpu::to_int8(y, E, SPAN, &in_e.q[size_t(n) * E], &in_e.d[size_t(n) * E / 32], &in_e.s[size_t(n) * E / 32]); }); };
            auto bias = [](const std::vector<float>& b) { return b.empty() ? nullptr : b.data(); };
            normed(l.an); times<3>({Job{&l.q, &in_e, Q.get(), bias(l.qb)}, Job{&l.k, &in_e, K_.get(), bias(l.kb)}, Job{&l.v, &in_e, V.get(), bias(l.vb)}}, N);
            pool->run(N, [&](int n) { const float* turned = &turns[size_t(pos + n) * HD]; float s[PARTS]; for (int h = 0; h < KH; h++) { const size_t r = size_t(h) * rows + pos + n; float *k = &K_[(size_t(n) * KH + h) * HD], *v = &V[(size_t(n) * KH + h) * HD]; if (!l.kn.empty()) cpu::rms_norm(k, l.kn.data(), C::EPS, HD, k); if (!l.kt.empty()) for (int i = 0; i < HD; i++) k[i] *= l.kt[size_t(h) * HD + i]; cpu::turn(k, turned, HD); cpu::to_int8(k, HD, 32, &l.ck[r * HD], &l.ks[r * PARTS], s); cpu::to_int8(v, HD, 32, &l.cv[r * HD], &l.vs[r * PARTS], s); } });
            pool->run(N * H, [&](int j) { const int n = j / H, h = j % H, len = pos + n + 1; float* x = &Q[size_t(j) * HD]; if (!l.qn.empty()) cpu::rms_norm(x, l.qn.data(), C::EPS, HD, x); if (!l.qt.empty()) for (int i = 0; i < HD; i++) x[i] *= l.qt[size_t(h) * HD + i]; cpu::turn(x, &turns[size_t(pos + n) * HD], HD); alignas(32) int8_t qi[HD]; float qd[PARTS], qs[PARTS]; cpu::to_int8(x, HD, 32, qi, qd, qs); thread_local std::vector<float> score; if (int(score.size()) < len + 8) score.resize(size_t(rows) + 8);
                const size_t at = size_t(h / (H / KH)) * rows; cpu::attend<HD>(qi, qd, &l.ck[at * HD], &l.ks[at * PARTS], &l.cv[at * HD], &l.vs[at * PARTS], len, 1.0f / std::sqrt(float(HD)), score.data(), &AO[size_t(j) * HD]); });
            pool->run(N, [&](int n) { constexpr int K = H * HD; cpu::to_int8(&AO[size_t(n) * K], K, SPAN, &wide.q[size_t(n) * K], &wide.d[size_t(n) * K / 32], &wide.s[size_t(n) * K / 32]); }); add(l.o, wide, N);
            normed(l.fn); times<2>({Job{&l.gate, &in_e, G.get(), nullptr}, Job{&l.up, &in_e, U.get(), nullptr}}, N);
            pool->run(N, [&](int n) { const size_t o = size_t(n) * FF; cpu::silu_mul(&G[o], &U[o], &U[o], FF); cpu::to_int8(&U[o], FF, SPAN, &mid.q[o], &mid.d[o / 32], &mid.s[o / 32]); }); add(l.down, mid, N); if (after) after(*this, i); }
    }
    void add(const Mat& m, const In& x, int N) { times<1>({Job{&m, &x, G.get(), nullptr}}, N); pool->run(N, [&](int n) { cpu::add_scaled(&G[size_t(n) * E], 1.0f, &X[size_t(n) * E], E); }); }
    void finish(int first, int n) {  // predictions after n tokens of the pass
        pool->awake(true); pool->run(n, [&](int i) { alignas(32) float y[E]; cpu::rms_norm(&X[size_t(first + i) * E], out_norm.data(), C::EPS, E, y); cpu::to_int8(y, E, SPAN, &in_e.q[size_t(i) * E], &in_e.d[size_t(i) * E / 32], &in_e.s[size_t(i) * E / 32]); }); times<1>({Job{&head, &in_e, logits_.get(), nullptr}}, n); pool->run(n, [&](int i) { best[i] = cpu::largest(&logits_[size_t(i) * C::VOCAB], C::VOCAB); }); pool->awake(false);
    }
    void pass(const int* t, int n) { body(t, n); finish(0, n); }
    void bulk(const int* t, int n) { may_stop(); const double a = secs(); body(t, n); pos += n; bulk_n += n; bulk_s += secs() - a; }
public:
    Engine(const std::string& path, int context, double scale, int batch) : file(path), ctx((context + 15) / 16 * 16), rows(ctx), cap(std::clamp(batch / 32 * 32, 32, MOST)) {
        if (file.signature() != C::signature) throw std::runtime_error(path + ": this module was built for a different file"); if (cpu::isa() == cpu::Isa::None) throw std::runtime_error("this processor has no AVX2"); if (scale > 1) throw BudgetError("this model reads at most " + std::to_string(file.arch_int("context_length", 0)) + " tokens");
        cpu::use_fast_cores(); const char* s = std::getenv("B4A_CPU_THREADS"); pool = std::make_unique<cpu::Pool>(s && *s ? std::clamp(std::atoi(s), 1, 256) : std::max(1, cpu::fast_cores().empty() ? int(std::thread::hardware_concurrency()) / 2 : int(cpu::fast_cores().size()) - 2), 60); load();
    }
    void reset() { pos = last_next = proposed = hint_n = 0; }
    int eval(const int* t, int n, float* logits) { while (n > cap) { bulk(t, cap); t += cap; n -= cap; } may_stop(); body(t, n); finish(n - 1, 1); pos += n; if (logits) std::memcpy(logits, logits_.get(), size_t(C::VOCAB) * 4); return last_next = best[0]; }
    void read(const int* t, int n) { if (n < 32 || n % 32) throw std::logic_error("read: bad batch"); for (int i = 0; i < n;) { const int k = std::min(cap, n - i); bulk(t + i, k); i += k; } }
    void feed(const int*, int, const float*, const int*, int) { throw std::runtime_error("pictures and sound need the graphics card"); }
    // Guesses come only from outside: see echo.hpp and guide.hpp.
    static constexpr int HINT_PAYS = 160;
    int hint(const int* g, int n) { hint_n = 0; if (!g) return W - 1; hint_n = std::max(0, std::min({n, W - 1, ctx - pos - 1})); std::copy(g, g + hint_n, hints); return hint_n; }
    int draft(int token, int, int* out) { int t[W]; const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); int n = 0; while (n < size && best[n] == t[n + 1]) n++; pos += n + 1; std::copy(best, best + n + 1, out); last_next = out[n]; return n + 1; }
    int propose(int token, int, int* t, const float** logits) { const int size = std::exchange(hint_n, 0); t[0] = token; std::copy(hints, hints + size, t + 1); pass(t, size + 1); proposed = size + 1; *logits = logits_.get(); return size; }
    void accept(int n) { if (n < 1 || n > proposed) throw std::logic_error("nothing to accept"); pos += n; proposed = 0; }
    int back(int n) { if (n < 1 || n > pos) return 0; pos = n; proposed = hint_n = 0; return 1; }
    // ---- Checkpoints. Going back only needs the position: rows of the cache stay until others take their place. A whole checkpoint has them too.
    struct MarkTop { int pos, last; bool whole; }; struct Mark : MarkTop { std::unique_ptr<uint8_t[]> data; size_t size = 0; };
    size_t mark_bytes(bool whole) const { return mark_bytes(whole, pos); } size_t mark_bytes(bool whole, int p) const { return whole ? size_t(C::LAYERS) * KH * p * ROW : 0; }
    void move(uint8_t* at, bool out, int p) { auto copy = [&](void* g, size_t b) { if (out) std::memcpy(at, g, b); else std::memcpy(g, at, b); at += b; }; const size_t n = p; for (auto& l : L) for (int h = 0; h < KH; h++) { const size_t a = size_t(h) * rows; copy(&l.ck[a * HD], n * HD); copy(&l.cv[a * HD], n * HD); copy(&l.ks[a * PARTS], n * PARTS * 4); copy(&l.vs[a * PARTS], n * PARTS * 4); } }
    Mark* mark(bool whole) { auto k = std::make_unique<Mark>(Mark{{pos, last_next, whole}, std::make_unique_for_overwrite<uint8_t[]>(mark_bytes(whole)), mark_bytes(whole)}); if (whole) move(k->data.get(), true, pos); return k.release(); }
    Mark* unpack(const void* h, size_t hn, size_t size) { auto k = std::make_unique<Mark>(); if (hn != sizeof(MarkTop)) throw std::runtime_error("a checkpoint of another version"); std::memcpy(static_cast<MarkTop*>(k.get()), h, hn); if (k->pos < 0 || k->pos >= ctx || k->last < 0 || k->last >= C::VOCAB || size != mark_bytes(k->whole, k->pos)) throw std::runtime_error("a damaged checkpoint"); k->data = std::make_unique_for_overwrite<uint8_t[]>(size); k->size = size; return k.release(); }
    void rewind(Mark& k) { if (!k.whole && k.pos > pos) throw std::logic_error("cannot go forward to a checkpoint"); if (k.whole) move(k.data.get(), false, k.pos); pos = k.pos; last_next = k.last; proposed = 0; }
    int session(const std::string& path, bool save) {
        std::unique_ptr<FILE, int (*)(FILE*)> f(fopen(path.c_str(), save ? "wb" : "rb"), [](FILE* p) { return p ? fclose(p) : 0; }); if (!f) throw std::runtime_error("cannot open " + path); char magic[32] = {}; snprintf(magic, sizeof magic, "B4ACP2 %s", C::signature); uint64_t size = 0; auto need = [&](bool ok) { if (!ok) throw std::runtime_error(path + (save ? ": could not write" : ": not a session of this model on the processor, or damaged")); };
        if (save) { std::unique_ptr<Mark> k(mark(true)); size = k->size; need(fwrite(magic, 32, 1, f.get()) == 1 && fwrite(static_cast<MarkTop*>(k.get()), sizeof(MarkTop), 1, f.get()) == 1 && fwrite(&size, 8, 1, f.get()) == 1 && fwrite(k->data.get(), 1, size, f.get()) == size); }
        else { char m[32]; MarkTop h{}; need(fread(m, 32, 1, f.get()) == 1 && !std::memcmp(m, magic, 32) && fread(&h, sizeof h, 1, f.get()) == 1 && fread(&size, 8, 1, f.get()) == 1 && h.whole); std::unique_ptr<Mark> k(unpack(&h, sizeof h, size)); need(fread(k->data.get(), 1, size, f.get()) == size); rewind(*k); } return last_next;
    }
    void seek(int cached, int position) { if (cached < pos || cached >= ctx || position != cached) throw std::runtime_error("cannot move there"); for (auto& l : L) for (int h = 0; h < KH; h++) for (int r = pos; r < cached; r++) { const size_t a = size_t(h) * rows + r; std::memset(&l.ck[a * HD], 0, HD); std::memset(&l.cv[a * HD], 0, HD); std::memset(&l.ks[a * PARTS], 0, PARTS * 4); std::memset(&l.vs[a * PARTS], 0, PARTS * 4); } pos = cached; }  // for speed tests: the skipped positions are empty
    void trace(int token) { body(&token, 1, [](Engine& e, int i) { double s = 0; for (int k = 0; k < E; k++) s += e.X[k]; printf("layer %d: %.4f %.4f %.4f ... %.4f sum %.5f\n", i, e.X[0], e.X[1], e.X[2], e.X[E - 1], s); }); finish(0, 1); printf("next %d\n", best[0]); fflush(stdout); pos++; }
    void save_profile(const std::string&) { throw std::runtime_error("this model has no experts"); }
    struct Status { int pos, ctx, resident, experts, experts_ram, lodging; double planned, runtime, dense, hot, free, uses = 0, uses_ram = 0, copied = 0; };
    Status status() { return {pos, ctx, ctx, 0, 0, 0, gib(dense_bytes + runtime_bytes), gib(runtime_bytes), gib(dense_bytes), 0, gib(cpu::ram_free())}; }
    std::string stats() {
        std::ostringstream s; s.precision(2); s << std::fixed << "on " << cpu::name() << " (" << pool->size() << " threads, " << (cpu::isa() == cpu::Isa::Vnni ? "AVX-VNNI" : "AVX2") << ") | context " << ctx << " (KV int8) | system RAM " << gib(dense_bytes + runtime_bytes) << " GiB (runtime " << gib(runtime_bytes) << ", weights " << gib(dense_bytes) << "), free " << gib(cpu::ram_free()) << " GiB";
        if (bulk_n) s << " | " << bulk_n << " prompt tokens in batches of up to " << cap << " at " << bulk_n / bulk_s << " tok/s"; return s.str();
    }
};
} // namespace b4a
