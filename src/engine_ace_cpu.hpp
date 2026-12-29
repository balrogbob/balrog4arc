// ACE-Step 1.5 on the processor, with the same parts and the same calls as on the card (engine_ace.hpp, planner_ace.hpp, vae_oobleck.hpp), so that pipeline_ace.hpp can use
// either. The transformers' matrices stay in bf16 as the files hold them and are widened while they are multiplied; everything else is in 32 bits. AVX2 and FMA.
// The forward pass follows ACE-Step's modeling_acestep_v15_turbo.py (MIT), the decoder's Stability AI's Oobleck as diffusers has it (Apache-2.0). The code is our own.
#pragma once
#include <functional>
#include <memory>
#include "cpu_moss.hpp"
#include "host_ace.hpp"

namespace b4a::ace::cpu {
using namespace moss::cpu;
constexpr int HD = 128, HEADS = 16, FEW = 8, QW = HEADS * HD, VW = FEW * HD;

// ---- matrices in bf16: panels of 16 rows, [n / 16][k][n % 16]
struct Wide { std::vector<uint16_t> w; size_t N = 0, K = 0; size_t bytes() const { return w.size() * 2; } };
inline Wide pack_wide(const std::vector<float>& w, size_t K) { const size_t rows = w.size() / K, N = (rows + 15) / 16 * 16; Wide m{std::vector<uint16_t>(N * K, 0), N, K}; spread(N / 16, [&](size_t p) { for (size_t r = 0; r < 16 && p * 16 + r < rows; r++) for (size_t k = 0; k < K; k++) { uint32_t u; std::memcpy(&u, &w[(p * 16 + r) * K + k], 4); m.w[(p * K + k) * 16 + r] = uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16); } }); return m; }
inline Wide wide_matrix(const SafeTensors& f, const std::vector<std::pair<std::string, size_t>>& parts, size_t K) { std::vector<float> w; for (auto& [n, rows] : parts) { const auto v = checked(f, n + ".weight", rows * K); w.insert(w.end(), v.begin(), v.end()); } return pack_wide(w, K); }

#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
inline __m256 wide8(const uint16_t* p) { return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16)); }
// M tokens by 16 rows. gate: the result times it is added to c; without one it replaces c.
template <int M> inline void wides(size_t K, const float* a, const uint16_t* b, float* c, size_t ldc, const float* gate) {
    __m256 s[M][2]; for (int m = 0; m < M; m++) s[m][0] = s[m][1] = _mm256_setzero_ps();
    for (size_t k = 0; k < K; k++) { _mm_prefetch(reinterpret_cast<const char*>(b + k * 16 + 512), _MM_HINT_T0); const __m256 x = wide8(b + k * 16), y = wide8(b + k * 16 + 8); for (int m = 0; m < M; m++) { const __m256 v = _mm256_broadcast_ss(a + size_t(m) * K + k); s[m][0] = _mm256_fmadd_ps(v, x, s[m][0]); s[m][1] = _mm256_fmadd_ps(v, y, s[m][1]); } }
    for (int m = 0; m < M; m++) for (int i = 0; i < 2; i++) { float* o = c + size_t(m) * ldc + i * 8; _mm256_storeu_ps(o, gate ? _mm256_fmadd_ps(s[m][i], _mm256_loadu_ps(gate + i * 8), _mm256_loadu_ps(o)) : s[m][i]); }
}
inline void swish_times(float* h, const float* g, size_t n) { for (size_t i = 0; i < n; i += 8) { const __m256 x = _mm256_loadu_ps(g + i); _mm256_storeu_ps(h + i, _mm256_mul_ps(_mm256_loadu_ps(h + i), _mm256_mul_ps(x, sigmoid8(x)))); } }
// o = x + share * sin^2(pi * turns * x)
inline void snake(const float* x, const float* turns, const float* share, float* o, size_t n) {
    for (size_t i = 0; i < n; i += 8) { const __m256 v = _mm256_loadu_ps(x + i), u = _mm256_mul_ps(v, _mm256_loadu_ps(turns + i)), r = _mm256_mul_ps(_mm256_sub_ps(u, _mm256_round_ps(u, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)), _mm256_set1_ps(3.14159265f)), q = _mm256_mul_ps(r, r);
        __m256 s = _mm256_set1_ps(-2.50521084e-8f); for (float c : {2.75573192e-6f, -1.98412698e-4f, 8.33333333e-3f, -1.66666667e-1f, 1.0f}) s = _mm256_fmadd_ps(s, q, _mm256_set1_ps(c)); s = _mm256_mul_ps(s, r); _mm256_storeu_ps(o + i, _mm256_fmadd_ps(_mm256_mul_ps(s, s), _mm256_loadu_ps(share + i), v)); }
}
#pragma clang attribute pop
// out: [S][ld]; x: [S][K]. rows: only these, whole sixteens.
inline void product(Threads& th, const Wide& m, const float* x, size_t S, float* out, size_t ld, const float* gate = nullptr, size_t first = 0, size_t rows = 0) {
    using Fn = void (*)(size_t, const float*, const uint16_t*, float*, size_t, const float*); static const Fn f[6] = {wides<1>, wides<2>, wides<3>, wides<4>, wides<5>, wides<6>}; if (!rows) rows = m.N;
    const size_t TOKENS = 48, ROWS = 128, a = (S + TOKENS - 1) / TOKENS, b = (rows + ROWS - 1) / ROWS;
    th.run(a * b, [&](size_t j) { const size_t t0 = j / b * TOKENS, t1 = std::min(S, t0 + TOKENS), r1 = std::min(rows, (j % b + 1) * ROWS); for (size_t r = j % b * ROWS; r < r1; r += 16) for (size_t t = t0; t < t1; t += 6) f[std::min<size_t>(6, t1 - t) - 1](m.K, x + t * m.K, &m.w[(first + r) * m.K], out + t * ld + r, ld, gate ? gate + r : nullptr); });
}
inline void each(Threads& th, size_t S, const std::function<void(size_t)>& f) { th.run((S + 15) / 16, [&](size_t j) { for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) f(t); }); }

// ---- attention. Keys and values lie in panels, too: k [head][t / 16][i][t % 16], v [head][i / 16][t][i % 16], with places for P tokens.
struct Past { size_t P = 0; Block<float> k, v; Past() = default; explicit Past(size_t room) : P((room + 15) / 16 * 16), k(FEW * P * HD), v(FEW * P * HD) { std::memset(k.p, 0, k.n * 4); std::memset(v.p, 0, v.n * 4); }
    void put(size_t t, const float* key, const float* value) { for (size_t h = 0; h < FEW; h++) { float *a = k.p + h * P * HD + t / 16 * 16 * HD + t % 16, *b = v.p + h * P * HD + t * 16; for (size_t i = 0; i < HD; i++) { a[i * 16] = key[h * HD + i]; b[i / 16 * P * 16 + i % 16] = value[h * HD + i]; } } } };
struct Span { size_t from, to; };  // which keys a query sees
enum class See { All, Past, Near, Five, Six };
inline Span seen(See s, size_t t, size_t n) { switch (s) { case See::Past: return {0, t + 1}; case See::Near: return {t > 128 ? t - 128 : 0, std::min(n, t + 129)}; case See::Five: return {t / 5 * 5, std::min(n, t / 5 * 5 + 5)}; case See::Six: return {t / 6 * 6, std::min(n, t / 6 * 6 + 6)}; default: return {0, n}; } }
// q, out: [S][16 heads][128]; the scale 1 / sqrt(128) is in q already. at: the first query's place.
inline void attention(Threads& th, const float* q, size_t S, const Past& p, size_t n, See see, float* out, size_t at = 0) {
    const size_t M = 24, parts = (S + M - 1) / M;
    th.run(HEADS * parts, [&](size_t j) { static thread_local Block<float> s; const size_t h = j / parts, t = j % parts * M, m = std::min(M, S - t), f = h * FEW / HEADS, a = seen(see, at + t, n).from / 16 * 16, b = (seen(see, at + t + m - 1, n).to + 15) / 16 * 16, w = b - a; if (s.n < M * w) s = Block<float>(M * (w + 256));
        multiply(m, HD, q + (t * HEADS + h) * HD, QW, p.k.p + (f * p.P + a) * HD, w, s.p, w, false); for (size_t i = 0; i < m; i++) { const Span r = seen(see, at + t + i, n); float* x = s.p + i * w; for (size_t k = a; k < r.from; k++) x[k - a] = -1e30f; soft(x, r.to - a, w); }
        using Fn = void (*)(size_t, const float*, size_t, const float*, float*, size_t, bool); static const Fn g[6] = {floats<1>, floats<2>, floats<3>, floats<4>, floats<5>, floats<6>};
        for (size_t c = 0; c < HD / 16; c++) for (size_t i = 0; i < m; i += 6) g[std::min<size_t>(6, m - i) - 1](w, s.p + i * w, w, p.v.p + (f * HD + c * 16) * p.P + a * 16, out + ((t + i) * HEADS + h) * HD + c * 16, QW, false); });
}
struct Heads { std::vector<float> q, k; Heads() = default; Heads(const SafeTensors& f, const std::string& p) : q(checked(f, p + "q_norm.weight", HD)), k(checked(f, p + "k_norm.weight", HD)) { for (auto& v : q) v *= 0.08838834764831845f; } };
inline void head(float* x, const float* norm, const float* turn_) { unit(x, norm, nullptr, x, HD); if (turn_) turn(x, turn_, turn_ + HD / 2, HD / 2); }

struct Room { Threads& q; struct { size_t used = 0; } mem; int most; Room(Threads& t, int tokens) : q(t), most(tokens) {} };

template <int D, int FF> class Stack {
public:
    struct Layer { std::vector<float> n1, n2; Wide qkv, o, up, gate, down; Heads h; };
    std::vector<Layer> layers; std::vector<float> last; size_t bytes = 0;
    Stack(const SafeTensors& f, const std::string& p, int count) : last(checked(f, p + "norm.weight", D)), ones_(D, 1.0f) {
        for (int i = 0; i < count; i++) { const std::string l = p + "layers." + std::to_string(i) + ".", a = l + "self_attn."; Layer y{checked(f, l + "input_layernorm.weight", D), checked(f, l + "post_attention_layernorm.weight", D), wide_matrix(f, {{a + "q_proj", QW}, {a + "k_proj", VW}, {a + "v_proj", VW}}, D), wide_matrix(f, {{a + "o_proj", D}}, QW), wide_matrix(f, {{l + "mlp.up_proj", FF}}, D), wide_matrix(f, {{l + "mlp.gate_proj", FF}}, D), wide_matrix(f, {{l + "mlp.down_proj", D}}, FF), Heads(f, a)};
            for (auto* m : {&y.qkv, &y.o, &y.up, &y.gate, &y.down}) bytes += m->bytes(); layers.push_back(std::move(y)); } }
    // x: [n][D]. past(i): where layer i leaves its keys and values and finds the earlier ones; the tokens stand at `at` and after it.
    void run(Threads& th, float* x, size_t n, const float* turns, See even, See odd, const std::function<Past&(int)>& past = {}, size_t at = 0) const {
        std::vector<float> h(n * D), y(n * (QW + 2 * VW)), a(n * QW), u(n * FF), g(n * FF); Past own; if (!past) own = Past(n);
        for (size_t i = 0; i < layers.size(); i++) { auto& l = layers[i]; Past& p = past ? past(int(i)) : own; const See s = i % 2 ? odd : even; attend(th, l, x, n, turns, p, at, s, h, y, a); forward(th, l, x, n, h, u, g); }
    }
    void attend(Threads& th, const Layer& l, float* x, size_t n, const float* turns, Past& p, size_t at, See s, std::vector<float>& h, std::vector<float>& y, std::vector<float>& a) const {
        each(th, n, [&](size_t t) { unit(x + t * D, l.n1.data(), nullptr, &h[t * D], D); }); product(th, l.qkv, h.data(), n, y.data(), QW + 2 * VW);
        each(th, n, [&](size_t t) { const float* r = turns + (at + t) * HD; float* v = &y[t * (QW + 2 * VW)]; for (int k = 0; k < HEADS; k++) { std::copy_n(v + k * HD, HD, &a[(t * HEADS + k) * HD]); head(&a[(t * HEADS + k) * HD], l.h.q.data(), r); } for (int k = 0; k < FEW; k++) head(v + QW + k * HD, l.h.k.data(), r); p.put(at + t, v + QW, v + QW + VW); });
        attention(th, a.data(), n, p, at + n, s, y.data(), at); product(th, l.o, y.data(), n, x, D, ones_.data()); }
    void forward(Threads& th, const Layer& l, float* x, size_t n, std::vector<float>& h, std::vector<float>& u, std::vector<float>& g) const {
        each(th, n, [&](size_t t) { unit(x + t * D, l.n2.data(), nullptr, &h[t * D], D); }); product(th, l.up, h.data(), n, u.data(), FF); product(th, l.gate, h.data(), n, g.data(), FF); each(th, n, [&](size_t t) { swish_times(&u[t * FF], &g[t * FF], FF); }); product(th, l.down, u.data(), n, x, D, ones_.data()); }
    void finish(float* x, size_t n) const { for (size_t t = 0; t < n; t++) unit(x + t * D, last.data(), nullptr, x + t * D, D); }
private:
    std::vector<float> ones_;
};

class Reader {
public:
    Reader(Threads& q, const std::string& path) : q_(q), f_(path), table_(f_, path, 1024, 28), stack_(f_, "", 28) {}
    size_t vram() const { return stack_.bytes; }
    std::vector<float> words(const std::vector<int>& ids) const { return table_.rows(ids); }
    std::vector<float> run(Room&, const std::vector<int>& ids) const { if (ids.empty()) throw std::runtime_error("the description is empty"); auto x = words(ids); stack_.run(q_, x.data(), ids.size(), rope(int(ids.size())).data(), See::Past, See::Past); stack_.finish(x.data(), ids.size()); return x; }
private:
    Threads& q_; SafeTensors f_; Table table_; Stack<1024, 3072> stack_;
};

struct Song { int n = 0; std::vector<Past> past; };

class Engine {
    struct Layer { std::vector<float> nc; Wide qkv, o, cq, ckv, co, up, gate, down; Heads h, ch; }; struct Dense { Wide w; std::vector<float> b; };
public:
    Engine(Threads& q, const std::string& path) : q_(q), f_(path), clock_(f_, path), codebook_(f_), ones_(WIDE, 1.0f), lyrics_(f_, "encoder.lyric_encoder.", 8), timbres_(f_, "encoder.timbre_encoder.", 4), codes_(f_, "detokenizer.", 2) {
        for (int i = 0; i < LAYERS; i++) { const std::string p = "decoder.layers." + std::to_string(i) + ".", a = p + "self_attn.", c = p + "cross_attn."; layers_.push_back({checked(f_, p + "cross_attn_norm.weight", WIDE), wide_matrix(f_, {{a + "q_proj", QW}, {a + "k_proj", VW}, {a + "v_proj", VW}}, WIDE), wide_matrix(f_, {{a + "o_proj", WIDE}}, QW), wide_matrix(f_, {{c + "q_proj", QW}}, WIDE), wide_matrix(f_, {{c + "k_proj", VW}, {c + "v_proj", VW}}, WIDE), wide_matrix(f_, {{c + "o_proj", WIDE}}, QW),
            wide_matrix(f_, {{p + "mlp.up_proj", DEEP}}, WIDE), wide_matrix(f_, {{p + "mlp.gate_proj", DEEP}}, WIDE), wide_matrix(f_, {{p + "mlp.down_proj", WIDE}}, DEEP), Heads(f_, a), Heads(f_, c)}); auto& l = layers_.back(); for (auto* m : {&l.qkv, &l.o, &l.cq, &l.ckv, &l.co, &l.up, &l.gate, &l.down}) bytes_ += m->bytes(); }
        in_ = {pack_wide(way_in(f_), 384), checked(f_, "decoder.proj_in.1.bias", WIDE)}; { std::vector<float> b; auto m = pack_wide(way_out(f_, b), WIDE); out_ = {std::move(m), b}; } auto dense = [&](const std::string& n, size_t N, size_t K, bool bias) { return Dense{wide_matrix(f_, {{n, N}}, K), bias ? checked(f_, n + ".bias", N) : std::vector<float>(N, 0.0f)}; };
        cond_ = dense("decoder.condition_embedder", WIDE, WIDE, true); text_ = dense("encoder.text_projector", WIDE, 1024, false); lyric_ = dense("encoder.lyric_encoder.embed_tokens", WIDE, 1024, true); timbre_ = dense("encoder.timbre_encoder.embed_tokens", WIDE, CH, true); code_in_ = dense("detokenizer.embed_tokens", WIDE, WIDE, true); code_out_ = dense("detokenizer.proj_out", CH, WIDE, true); fives_ = checked(f_, "detokenizer.special_tokens", 5 * WIDE);
        for (auto* d : {&in_, &out_, &cond_, &text_, &lyric_, &timbre_, &code_in_, &code_out_}) bytes_ += d->w.bytes(); bytes_ += lyrics_.bytes + timbres_.bytes + codes_.bytes;
    }
    size_t vram() const { return bytes_; }
    void spell(int code, float* to) const { codebook_.spell(code, to); }
    std::vector<float> nothing() const { return checked(f_, "null_condition_emb", WIDE); }  // the condition's row for "without a description", for the full model's guidance; one is enough, since all would be alike
    std::vector<float> decode(Room&, const std::vector<int>& codes) const {
        std::vector<float> out; constexpr size_t MOST = 400;
        for (size_t at = 0; at < codes.size(); at += MOST) { const size_t n = std::min(MOST, codes.size() - at); std::vector<float> x(n * WIDE), z(n * 5 * WIDE); for (size_t i = 0; i < n; i++) spell(codes[at + i], &x[i * WIDE]); const auto y = through(code_in_, x); for (size_t i = 0; i < n; i++) for (int j = 0; j < 5; j++) for (int k = 0; k < WIDE; k++) z[(i * 5 + j) * WIDE + k] = y[i * WIDE + k] + fives_[j * WIDE + k];
            codes_.run(q_, z.data(), n * 5, rope(int(n * 5), 5).data(), See::Five, See::Five); codes_.finish(z.data(), n * 5); const auto o = through(code_out_, z); out.insert(out.end(), o.begin(), o.end()); }
        return out;
    }
    std::vector<float> condition(Room&, const std::vector<float>& text, const std::vector<float>& lyric, const std::vector<float>& recording) const {
        auto part = [&](const Dense& in, const Stack<WIDE, DEEP>& s, const std::vector<float>& v, size_t keep) { auto x = through(in, v); const size_t n = x.size() / WIDE; s.run(q_, x.data(), n, rope(int(n)).data(), See::Near, See::All); if (keep) x.resize(keep * WIDE); s.finish(x.data(), x.size() / WIDE); return x; };
        auto rows = part(lyric_, lyrics_, lyric, 0); for (auto& v : {part(timbre_, timbres_, recording, 1), through(text_, text)}) rows.insert(rows.end(), v.begin(), v.end()); return rows;
    }
    Song song(Room&, const std::vector<float>& rows) const {
        Song s; const auto x = through(cond_, rows); const size_t n = x.size() / WIDE; s.n = int(n); std::vector<float> y(n * 2 * VW);
        for (auto& l : layers_) { product(q_, l.ckv, x.data(), n, y.data(), 2 * VW); Past p(n); each(q_, n, [&](size_t t) { float* v = &y[t * 2 * VW]; for (int k = 0; k < FEW; k++) head(v + k * HD, l.ch.k.data(), nullptr); p.put(t, v, v + VW); }); s.past.push_back(std::move(p)); } return s;
    }
    void times(const std::vector<float>& t) { turns_ = clock_.turns(f_, t, 1.0f); steps_ = t.size(); }
    void length(int rows) { rope_ = rope((rows + 1) / 2); rows_ = rows; }
    void step(Room&, const std::vector<float>& context, const std::vector<float>& x0, const Song& song, size_t which, std::vector<float>& out) const {
        if (which >= steps_) throw std::runtime_error("there is no such step"); const size_t n = size_t(rows_ + 1) / 2; std::vector<float> in(n * 384, 0.0f); for (int r = 0; r < rows_; r++) { std::copy_n(&context[size_t(r) * 128], 128, &in[size_t(r) * 192]); std::copy_n(&x0[size_t(r) * CH], CH, &in[size_t(r) * 192 + 128]); }
        auto x = through(in_, in); constexpr size_t QKV = QW + 2 * VW; std::vector<float> h(n * WIDE), y(n * QKV), a(n * QW), u(n * DEEP), g(n * DEEP); Past p(n); const float* m = &turns_[which * Clock::STEP];
        for (int i = 0; i < LAYERS; i++, m += 6 * WIDE) { auto& l = layers_[i];
            each(q_, n, [&](size_t t) { unit(&x[t * WIDE], m, m + WIDE, &h[t * WIDE], WIDE); }); product(q_, l.qkv, h.data(), n, y.data(), QKV);
            each(q_, n, [&](size_t t) { const float* r = &rope_[t * HD]; float* v = &y[t * QKV]; for (int k = 0; k < HEADS; k++) { float* o = &a[(t * HEADS + k) * HD]; std::copy_n(v + k * HD, HD, o); head(o, l.h.q.data(), r); } for (int k = 0; k < FEW; k++) head(v + QW + k * HD, l.h.k.data(), r); p.put(t, v + QW, v + QW + VW); });
            attention(q_, a.data(), n, p, n, i % 2 ? See::All : See::Near, y.data()); product(q_, l.o, y.data(), n, x.data(), WIDE, m + 2 * WIDE);
            each(q_, n, [&](size_t t) { unit(&x[t * WIDE], l.nc.data(), nullptr, &h[t * WIDE], WIDE); }); product(q_, l.cq, h.data(), n, a.data(), QW); each(q_, n, [&](size_t t) { for (int k = 0; k < HEADS; k++) head(&a[(t * HEADS + k) * HD], l.ch.q.data(), nullptr); }); attention(q_, a.data(), n, song.past[i], size_t(song.n), See::All, y.data()); product(q_, l.co, y.data(), n, x.data(), WIDE, ones_.data());
            each(q_, n, [&](size_t t) { unit(&x[t * WIDE], m + 3 * WIDE, m + 4 * WIDE, &h[t * WIDE], WIDE); }); product(q_, l.up, h.data(), n, u.data(), DEEP); product(q_, l.gate, h.data(), n, g.data(), DEEP); each(q_, n, [&](size_t t) { swish_times(&u[t * DEEP], &g[t * DEEP], DEEP); }); product(q_, l.down, u.data(), n, x.data(), WIDE, m + 5 * WIDE); }
        each(q_, n, [&](size_t t) { unit(&x[t * WIDE], m, m + WIDE, &h[t * WIDE], WIDE); }); out = through(out_, h); out.resize(size_t(rows_) * CH); for (size_t i = 0; i < out.size(); i += 61) if (!std::isfinite(out[i])) throw std::runtime_error("the music model met a value that is not a number");
    }
private:
    std::vector<float> through(const Dense& d, const std::vector<float>& x) const { const size_t n = x.size() / d.w.K, N = d.b.size(); std::vector<float> o(n * d.w.N); product(q_, d.w, x.data(), n, o.data(), d.w.N); if (d.w.N != N) for (size_t t = 0; t < n; t++) std::copy_n(&o[t * d.w.N], N, &o[t * N]); o.resize(n * N); each(q_, n, [&](size_t t) { for (size_t k = 0; k < N; k++) o[t * N + k] += d.b[k]; }); return o; }
    Threads& q_; SafeTensors f_; Clock clock_; Codebook codebook_; std::vector<float> ones_; Stack<WIDE, DEEP> lyrics_, timbres_, codes_; std::vector<Layer> layers_; Dense in_, out_, cond_, text_, lyric_, timbre_, code_in_, code_out_; std::vector<float> fives_, turns_, rope_; size_t bytes_ = 0, steps_ = 0; int rows_ = 0;
};

// Hears a recording as the planner's codes, one for every five rows of music: what a cover starts from.
class Listener {
public:
    Listener(Threads& q, const std::string& path) : q_(q), f_(path), rounder_(f_), stack_(f_, "tokenizer.attention_pooler.", 2), in_(wide_matrix(f_, {{"tokenizer.audio_acoustic_proj", WIDE}}, CH)), words_(wide_matrix(f_, {{"tokenizer.attention_pooler.embed_tokens", WIDE}}, WIDE)), in_b_(checked(f_, "tokenizer.audio_acoustic_proj.bias", WIDE)), words_b_(checked(f_, "tokenizer.attention_pooler.embed_tokens.bias", WIDE)), sum_(checked(f_, "tokenizer.attention_pooler.special_token", WIDE)) {}
    std::vector<int> run(Room&, const std::vector<float>& rows) const {  // rows: [5 n][64]
        std::vector<int> out; constexpr size_t MOST = 340; const size_t all = rows.size() / CH / 5;
        for (size_t at = 0; at < all; at += MOST) { const size_t n = std::min(MOST, all - at); std::vector<float> x(n * 5 * WIDE), y(n * 5 * WIDE), z(n * 6 * WIDE); auto dense = [&](const Wide& w, const std::vector<float>& b, const float* from, float* to) { product(q_, w, from, n * 5, to, WIDE); for (size_t t = 0; t < n * 5; t++) for (int k = 0; k < WIDE; k++) to[t * WIDE + k] += b[k]; };
            dense(in_, in_b_, &rows[at * 5 * CH], x.data()); dense(words_, words_b_, x.data(), y.data()); for (size_t i = 0; i < n; i++) { std::copy(sum_.begin(), sum_.end(), &z[i * 6 * WIDE]); std::copy_n(&y[i * 5 * WIDE], 5 * WIDE, &z[(i * 6 + 1) * WIDE]); }
            stack_.run(q_, z.data(), n * 6, rope(int(n * 6), 6).data(), See::Six, See::Six); stack_.finish(z.data(), n * 6); for (size_t i = 0; i < n; i++) out.push_back(rounder_.code(&z[i * 6 * WIDE])); }
        return out;
    }
private:
    Threads& q_; SafeTensors f_; Rounder rounder_; Stack<WIDE, DEEP> stack_; Wide in_, words_; std::vector<float> in_b_, words_b_, sum_;
};

// The song planner. Both songs' tokens go through the matrices together.
class Planner {
public:
    static constexpr int LAYERS = 28, FIRST_CODE = ace::FIRST_CODE, CODES = ace::CODES, WORDS = FIRST_CODE;
    Planner(Threads& q, const std::string& path, bool = true) : q_(q), f_(path), table_(f_, path, WIDE, LAYERS), stack_(f_, "", LAYERS), head_(wide_matrix(f_, {{"embed_tokens", size_t(table_.count())}}, WIDE)), x_(2 * WIDE) { if (table_.count() < FIRST_CODE + CODES) throw std::runtime_error(path + " is not ACE-Step's planner"); }
    size_t vram() const { return stack_.bytes + head_.bytes() + (past_[0].empty() ? 0 : past_[0][0].k.n * 4 * 4 * LAYERS); }
    void rest() {}  // nothing is ever left at work here
    void begin(Room&, const std::vector<int> prompt[2], int more) {
        const size_t room = std::max(prompt[0].size(), prompt[1].size()) + more; if (room > room_) { for (auto& p : past_) { p.clear(); for (int i = 0; i < LAYERS; i++) p.emplace_back(room); } room_ = room; turns_ = rope(int(room)); }
        for (int s = 0; s < 2; s++) { auto x = table_.rows(prompt[s]); const size_t n = prompt[s].size(); if (!n) throw std::runtime_error("the prompt is empty"); stack_.run(q_, x.data(), n, turns_.data(), See::Past, See::Past, [&](int i) -> Past& { return past_[s][i]; }); std::copy_n(&x[(n - 1) * WIDE], WIDE, &x_[s * WIDE]); n_[s] = n; }
    }
    void step(int token) {
        if (n_[0] >= room_ || n_[1] >= room_) throw std::runtime_error("the planner has no room for a longer song"); table_.row(token, x_.data()); std::copy_n(x_.data(), WIDE, &x_[WIDE]); constexpr size_t QKV = QW + 2 * VW; std::vector<float> h(2 * WIDE), y(2 * QKV), a(2 * QW), u(2 * DEEP), g(2 * DEEP);
        for (int i = 0; i < LAYERS; i++) { auto& l = stack_.layers[i]; for (int s = 0; s < 2; s++) unit(&x_[s * WIDE], l.n1.data(), nullptr, &h[s * WIDE], WIDE); product(q_, l.qkv, h.data(), 2, y.data(), QKV);
            for (int s = 0; s < 2; s++) { const float* r = &turns_[n_[s] * HD]; float* v = &y[s * QKV]; std::copy_n(v, QW, &a[s * QW]); for (int k = 0; k < HEADS; k++) head(&a[s * QW + k * HD], l.h.q.data(), r); for (int k = 0; k < FEW; k++) head(v + QW + k * HD, l.h.k.data(), r); past_[s][i].put(n_[s], v + QW, v + QW + VW); }
            for (int s = 0; s < 2; s++) attention(q_, &a[s * QW], 1, past_[s][i], n_[s] + 1, See::Past, &h[s * QW], n_[s]); static_assert(QW == WIDE); product(q_, l.o, h.data(), 2, x_.data(), WIDE, ones_.data()); stack_.forward(q_, l, x_.data(), 2, h, u, g); }
        n_[0]++; n_[1]++;
    }
    void scores(int first, int count, std::vector<float> out[2]) {
        const size_t r0 = first / 16 * 16, rows = (first + count - r0 + 15) / 16 * 16; std::vector<float> h(2 * WIDE), o(2 * rows); for (int s = 0; s < 2; s++) unit(&x_[s * WIDE], stack_.last.data(), nullptr, &h[s * WIDE], WIDE); product(q_, head_, h.data(), 2, o.data(), rows, nullptr, r0, rows);
        for (int s = 0; s < 2; s++) { const auto b = o.begin() + s * rows + (first - r0); out[s].assign(b, b + count); } if (!std::isfinite(out[0][0]) || !std::isfinite(out[1][0])) throw std::runtime_error("the planner met a value that is not a number");
    }
    void measure(int, const std::function<void(const char*, double)>&) {}
private:
    Threads& q_; SafeTensors f_; Table table_; Stack<WIDE, DEEP> stack_; Wide head_; std::vector<float> x_, turns_, ones_ = std::vector<float>(WIDE, 1.0f); std::vector<Past> past_[2]; size_t room_ = 0, n_[2] = {0, 0};
};

// The sound decoder. A sound is [EDGE + n + EDGE][channels], silent at both ends. A convolution is one matrix for every place it looks at.
class SoundParts {
public:
    size_t vram() const { return bytes_; }
protected:
    struct Conv { std::vector<Floats> w; std::vector<float> b; int in = 0, out = 0; }; struct Curve { std::vector<float> turns, share; }; struct Unit { Curve s1, s2; Conv c1, c2; }; struct Stage { Curve s; Conv up; Unit u[3]; };
    struct Sound { Block<float> p; size_t c = 0, n = 0; Sound(size_t channels, size_t length) : p((length + 2 * EDGE) * channels), c(channels), n(length) { quiet(); } float* at(ptrdiff_t t) { return p.p + (t + ptrdiff_t(EDGE)) * ptrdiff_t(c); } void quiet() { std::memset(p.p, 0, EDGE * c * 4); std::memset(at(ptrdiff_t(n)), 0, EDGE * c * 4); } };
    static constexpr size_t EDGE = 27; static constexpr int GROW[5] = {10, 6, 4, 4, 2}, WIDTH[6] = {2048, 1024, 512, 256, 128, 128}, HOP = 1920, OVER = 16;
    SoundParts(Threads& q, const std::string& path, int piece) : q_(q), f_(path), piece_(piece) {}
    void bend(const Curve& c, Sound& a, Sound& b) const { q_.run((a.n + 511) / 512, [&](size_t j) { for (size_t t = j * 512; t < std::min(a.n, j * 512 + 512); t++) snake(a.at(ptrdiff_t(t)), c.turns.data(), c.share.data(), b.at(ptrdiff_t(t)), a.c); }); }
    using Fn = void (*)(size_t, const float*, size_t, const float*, float*, size_t, bool); static Fn kernel(size_t m) { static const Fn f[6] = {floats<1>, floats<2>, floats<3>, floats<4>, floats<5>, floats<6>}; return f[std::min<size_t>(6, m) - 1]; }
    void convolve(const Conv& w, Sound& a, Sound& b, int apart, bool add) const {
        const int P = int(w.w.size()); constexpr size_t TOKENS = 96, PANELS = 8; const size_t rows = b.c / 16, x = (a.n + TOKENS - 1) / TOKENS, y = (rows + PANELS - 1) / PANELS;
        q_.run(x * y, [&](size_t j) { const size_t t0 = j / y * TOKENS, t1 = std::min(a.n, t0 + TOKENS); for (size_t r = j % y * PANELS; r < std::min(rows, (j % y + 1) * PANELS); r++) { for (size_t t = t0; t < t1; t++) { float* o = b.at(ptrdiff_t(t)) + r * 16; for (int i = 0; i < 16; i++) o[i] = (add ? o[i] : 0.0f) + w.b[r * 16 + i]; }
            for (int p = 0; p < P; p++) for (size_t t = t0; t < t1; t += 6) kernel(t1 - t)(a.c, a.at(ptrdiff_t(t) + (p - P / 2) * apart), a.c, &w.w[p].w[r * a.c * 16], b.at(ptrdiff_t(t)) + r * 16, b.c, true); } });
    }
    void lengthen(const Conv& w, Sound& a, Sound& b, int S) const {  // every value reaches 2 S new places; S / 2 at the start fall away
        constexpr size_t TOKENS = 48, PANELS = 8; const size_t rows = b.c / 16, count = a.n + 1, x = (count + TOKENS - 1) / TOKENS, y = (rows + PANELS - 1) / PANELS;
        q_.run(x * y * S, [&](size_t j) { const int q = int(j % S); const size_t i = j / S, t0 = i / y * TOKENS, t1 = std::min(count, t0 + TOKENS); for (size_t r = i % y * PANELS; r < std::min(rows, (i % y + 1) * PANELS); r++) for (size_t t = t0; t < t1; t += 6) { const size_t m = std::min<size_t>(6, t1 - t); float* o = b.at(ptrdiff_t(t) * S + q - S / 2) + r * 16;
            for (size_t k = 0; k < m; k++) std::copy_n(&w.b[r * 16], 16, o + k * S * b.c); for (int p = 0; p < 2; p++) kernel(m)(a.c, a.at(ptrdiff_t(t) - p), a.c, &w.w[size_t(p) * S + q].w[r * a.c * 16], o, size_t(S) * b.c, true); } });
        b.quiet();
    }
    void shorten(const Conv& w, Sound& a, Sound& b, int S) const {  // 2 S places of a, starting S / 2 early, make one moment of b
        constexpr size_t TOKENS = 48, PANELS = 8; const size_t rows = b.c / 16, x = (b.n + TOKENS - 1) / TOKENS, y = (rows + PANELS - 1) / PANELS;
        q_.run(x * y, [&](size_t j) { const size_t t0 = j / y * TOKENS, t1 = std::min(b.n, t0 + TOKENS); for (size_t r = j % y * PANELS; r < std::min(rows, (j % y + 1) * PANELS); r++) { for (size_t t = t0; t < t1; t++) std::copy_n(&w.b[r * 16], 16, b.at(ptrdiff_t(t)) + r * 16);
            for (int p = 0; p < 2 * S; p++) for (size_t t = t0; t < t1; t += 6) kernel(t1 - t)(a.c, a.at(ptrdiff_t(t) * S + p - S / 2), size_t(S) * a.c, &w.w[p].w[r * a.c * 16], b.at(ptrdiff_t(t)) + r * 16, b.c, true); } });
    }
    std::vector<float> weights(const std::string& n, size_t first, size_t rest) const { auto g = checked(f_, n + ".weight_g", first), v = checked(f_, n + ".weight_v", first * rest); for (size_t i = 0; i < first; i++) { double s = 0; for (size_t k = 0; k < rest; k++) s += double(v[i * rest + k]) * v[i * rest + k]; const float m = float(g[i] / std::sqrt(s)); for (size_t k = 0; k < rest; k++) v[i * rest + k] *= m; } return v; }
    Conv conv(const std::string& n, int in, int out, int places) { const auto w = weights(n, size_t(out), size_t(in) * places); Conv c; c.in = in; c.out = (out + 15) / 16 * 16; for (int s = 0; s < places; s++) { std::vector<float> m(size_t(c.out) * in, 0.0f); for (int o = 0; o < out; o++) for (int k = 0; k < in; k++) m[size_t(o) * in + k] = w[(size_t(o) * in + k) * places + s]; c.w.push_back(pack_floats(m.data(), size_t(c.out), size_t(in))); bytes_ += m.size() * 4; } if (f_.find(n + ".bias")) c.b = f_.floats(n + ".bias"); c.b.resize(size_t(c.out), 0.0f); return c; }
    Conv longer(const std::string& n, int in, int out, int S) { const auto w = weights(n, size_t(in), size_t(out) * 2 * S); Conv c; c.in = in; c.out = out; for (int s = 0; s < 2 * S; s++) { std::vector<float> m(size_t(out) * in); for (int k = 0; k < in; k++) for (int o = 0; o < out; o++) m[size_t(o) * in + k] = w[(size_t(k) * out + o) * 2 * S + s]; c.w.push_back(pack_floats(m.data(), size_t(out), size_t(in))); bytes_ += m.size() * 4; } c.b = checked(f_, n + ".bias", size_t(out)); return c; }
    Curve curve(const std::string& n, int c) { auto a = checked(f_, n + ".alpha", size_t(c)), b = checked(f_, n + ".beta", size_t(c)); for (auto& v : a) v = float(std::exp(double(v)) / 3.14159265358979323846); for (auto& v : b) v = float(1 / (std::exp(double(v)) + 1e-9)); return {a, b}; }
    Threads& q_; SafeTensors f_; int piece_; size_t bytes_ = 0;
};
class SoundDecoder : public SoundParts {
public:
    SoundDecoder(Threads& q, const std::string& path, int piece = 256) : SoundParts(q, path, piece) {
        if (!f_.find("decoder.block.4.res_unit3.conv2.weight_g") || f_.at("decoder.conv1.weight_v").dims != std::vector<uint64_t>{2048, 64, 7}) throw std::runtime_error(path + " is not ACE-Step's sound decoder"); in_ = conv("decoder.conv1", 64, 2048, 7);
        for (int i = 0; i < 5; i++) { const std::string p = "decoder.block." + std::to_string(i) + "."; stage_[i].s = curve(p + "snake1", WIDTH[i]); stage_[i].up = longer(p + "conv_t1", WIDTH[i], WIDTH[i + 1], GROW[i]); for (int k = 0; k < 3; k++) { const std::string u = p + "res_unit" + std::to_string(k + 1) + "."; auto& r = stage_[i].u[k]; const int C = WIDTH[i + 1]; r.s1 = curve(u + "snake1", C); r.c1 = conv(u + "conv1", C, C, 7); r.s2 = curve(u + "snake2", C); r.c2 = conv(u + "conv2", C, C, 1); } }
        end_ = curve("decoder.snake1", 128); out_ = conv("decoder.conv2", 128, 2, 7);
    }
    std::vector<float> decode(const std::vector<float>& rows, const std::function<bool(float)>& done = {}) const {
        const int n = int(rows.size() / CH), most = std::min(n, piece_), step = piece_ - 2 * OVER; if (n < 1) throw std::runtime_error("no music to decode"); std::vector<float> all(size_t(n) * HOP * 2);
        for (int at = 0; at < n; at += step) { const int from = std::max(0, std::min(at - OVER, n - most)), last = std::min(n, at + step); Sound s = run(&rows[size_t(from) * CH], size_t(most)); for (size_t t = size_t(at) * HOP; t < size_t(last) * HOP; t++) for (int c = 0; c < 2; c++) all[t * 2 + c] = s.at(ptrdiff_t(t) - ptrdiff_t(from) * HOP)[c]; if (done && !done(float(last) / n)) return {}; }
        return all;
    }
private:
    Sound run(const float* rows, size_t n) const {
        Sound a(CH, n); std::copy_n(rows, n * CH, a.at(0)); Sound s(2048, n); convolve(in_, a, s, 1, false);
        for (int i = 0; i < 5; i++) { auto& g = stage_[i]; bend(g.s, s, s); Sound b(size_t(WIDTH[i + 1]), n * GROW[i]); lengthen(g.up, s, b, GROW[i]); n *= GROW[i]; Sound u(b.c, n), v(b.c, n); int apart = 1; for (auto& r : g.u) { bend(r.s1, b, u); convolve(r.c1, u, v, apart, false); bend(r.s2, v, u); convolve(r.c2, u, b, 1, true); apart *= 3; } s = std::move(b); }
        bend(end_, s, s); Sound o(16, n); convolve(out_, s, o, 1, false); return o;
    }
    Conv in_, out_; Curve end_; Stage stage_[5];
};
// The other way round: sound to rows of music, 1,920 values of each channel to one row of 64. The most likely row is taken, where ACE-Step draws one close to it.
class SoundEncoder : public SoundParts {
    struct Part { Unit u[3]; Curve s; Conv down; };
public:
    SoundEncoder(Threads& q, const std::string& path, int piece = 256) : SoundParts(q, path, piece) {
        in_ = conv("encoder.conv1", 2, 128, 7); for (int i = 0; i < 5; i++) { const std::string p = "encoder.block." + std::to_string(i) + "."; const int C = WIDTH[5 - i]; auto& g = part_[i]; for (int k = 0; k < 3; k++) { const std::string u = p + "res_unit" + std::to_string(k + 1) + "."; auto& r = g.u[k]; r.s1 = curve(u + "snake1", C); r.c1 = conv(u + "conv1", C, C, 7); r.s2 = curve(u + "snake2", C); r.c2 = conv(u + "conv2", C, C, 1); }
            g.s = curve(p + "snake1", C); g.down = conv(p + "conv1", C, WIDTH[4 - i], 2 * GROW[4 - i]); }
        end_ = curve("encoder.snake1", 2048); out_ = conv("encoder.conv2", 2048, 128, 3);
    }
    std::vector<float> encode(const std::vector<float>& sound, const std::function<bool(float)>& done = {}) const {
        const size_t have = sound.size() / 2; const int n = int((have + HOP - 1) / HOP), most = std::min(n, piece_), step = piece_ - 2 * OVER; if (n < 1) throw std::runtime_error("no sound to read"); std::vector<float> all(size_t(n) * CH);
        for (int at = 0; at < n; at += step) { const int from = std::max(0, std::min(at - OVER, n - most)), last = std::min(n, at + step); const size_t first = size_t(from) * HOP, count = size_t(most) * HOP; Sound a(2, count); std::memset(a.at(0), 0, count * 8); if (first < have) std::copy_n(&sound[first * 2], std::min(count, have - first) * 2, a.at(0));
            Sound s = run(a); for (int t = at; t < last; t++) std::copy_n(s.at(t - from), CH, &all[size_t(t) * CH]); if (done && !done(float(last) / n)) return {}; }
        return all;
    }
private:
    Sound run(Sound& a) const {
        size_t n = a.n; Sound b(128, n); convolve(in_, a, b, 1, false);
        for (int i = 0; i < 5; i++) { auto& g = part_[i]; { Sound u(b.c, n), v(b.c, n); int apart = 1; for (auto& r : g.u) { bend(r.s1, b, u); convolve(r.c1, u, v, apart, false); bend(r.s2, v, u); convolve(r.c2, u, b, 1, true); apart *= 3; } } bend(g.s, b, b); const int S = GROW[4 - i]; n /= S; Sound c(size_t(WIDTH[4 - i]), n); shorten(g.down, b, c, S); b = std::move(c); }
        bend(end_, b, b); Sound o(128, n); convolve(out_, b, o, 1, false); return o;
    }
    Conv in_, out_; Curve end_; Part part_[5];
};
} // namespace b4a::ace::cpu
