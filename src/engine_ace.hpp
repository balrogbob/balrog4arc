// ACE-Step 1.5's transformers from their .safetensors files: the reader of texts, the encoders of lyrics and timbre, the way back from the planner's codes, and
// the large one that makes the music. The files hold bf16. The matrices become fp16, which holds the same numbers, or are rounded to int8 when they are loaded, with the inputs'
// rotation that MOSS-Image's files use (kernels_moss.hpp). For the music model int8 is too coarse: one step came out 16 % off, in the authors' own code as well. The forward pass follows ACE-Step's modeling_acestep_v15_turbo.py (MIT). The code is our own.
//
// Music is 25 rows of 64 numbers per second; the large model takes two rows as one token. T, the number of tokens a kernel sees, is a multiple of 128.
#pragma once
#include <algorithm>
#include <memory>
#include "carry_ace.hpp"
#include "engine_moss.hpp"
#include "kernels_ace.hpp"

namespace b4a::ace {
constexpr int CH = 64, WIDE = 2048, DEEP = 6144, LAYERS = 24;
inline int pad(int n) { return (n + PAD - 1) / PAD * PAD; }
struct Big { void* w = nullptr; float* s = nullptr; int N = 0, K = 0; };  // s: the rows' scales, which only int8 has
struct Fp16 { half* w = nullptr; float* b = nullptr; int N = 0, K = 0; };

inline std::vector<float> checked(const SafeTensors& f, const std::string& n, size_t size) { auto v = f.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
// Several matrices with the same input as one, in fp16 or with each row turned and rounded. pairs: hidden rows, then as many gates.
inline Big big_matrix(Memory& mem, const SafeTensors& f, const std::vector<std::pair<std::string, size_t>>& parts, size_t K, bool wide, bool pairs = false) {
    if (wide) { std::vector<float> w; for (auto& [name, rows] : parts) { const auto v = checked(f, name + ".weight", rows * K); w.insert(w.end(), v.begin(), v.end()); } const size_t R = (w.size() / K + 255) / 256 * 256; w.resize(R * K, 0.0f); return {mem.put<half>(pack_half(w.data(), R, K, pairs)), nullptr, int(R), int(K)}; }
    size_t N = 0; for (auto& p : parts) N += p.second; const size_t R = (N + 255) / 256 * 256; std::vector<int8_t> w(R * K, 0); std::vector<float> s(R, 0.0f); size_t at = 0;
    for (auto& [name, rows] : parts) { const auto v = checked(f, name + ".weight", rows * K);
        spread(rows, [&](size_t r) { std::vector<float> x(&v[r * K], &v[r * K] + K); for (size_t g = 0; g < K; g += 256) for (int d = 1; d < 256; d *= 4) for (int i = 0; i < 256; i++) if (!(i / d % 4)) { float *p = &x[g + i], a = p[0], b = p[d], c = p[2 * d], e = p[3 * d], h = (a + b + c + e) * 0.5f; p[0] = h - e; p[d] = h - c; p[2 * d] = h - b; p[3 * d] = h - a; }
            float m = 0; for (float y : x) m = std::max(m, std::fabs(y)); if (!(m < 1e6f)) throw std::runtime_error(name + " holds a value that is not a number"); const float k = m > 0 ? 127 / m : 0; s[at + r] = m / 127; for (size_t i = 0; i < K; i++) w[(at + r) * K + i] = int8_t(std::lrint(x[i] * k)); });
        at += rows; }
    auto o = pack(w.data(), s.data(), R, K, pairs); return {mem.put<int8_t>(o.w), mem.put<float>(o.scale), int(R), int(K)};
}
inline Fp16 half_matrix(Memory& mem, const std::vector<float>& w, const std::vector<float>& bias, size_t N, size_t K) { if (w.size() != N * K) throw std::runtime_error("a matrix has an unexpected size"); return {mem.put<half>(pack_half(w.data(), N, K, false)), bias.empty() ? nullptr : mem.put<float>(bias), int(N), int(K)}; }
inline Fp16 half_matrix(Memory& mem, const SafeTensors& f, const std::string& n, size_t N, size_t K, bool bias = true) { return half_matrix(mem, checked(f, n + ".weight", N * K), bias ? checked(f, n + ".bias", N) : std::vector<float>{}, N, K); }
// The positions' angles, [token][cos of 64, sin of 64]. wrap: the count starts again after so many tokens.
inline std::vector<float> rope(int T, int wrap = 1 << 30, int first = 0) {
    std::vector<float> r(size_t(T) * HD); double f[64]; for (int i = 0; i < 64; i++) f[i] = std::pow(1e6, -i / 64.0);
    for (int t = 0; t < T; t++) for (int i = 0; i < 64; i++) { const double a = (first + t) % wrap * f[i]; r[size_t(t) * HD + i] = float(std::cos(a)); r[size_t(t) * HD + 64 + i] = float(std::sin(a)); } return r;
}
struct Heads { float *q = nullptr, *k = nullptr; };
inline Heads head_norms(Memory& mem, const SafeTensors& f, const std::string& p) { auto a = checked(f, p + "q_norm.weight", HD), b = checked(f, p + "k_norm.weight", HD); for (auto& v : a) v *= 0.08838834764831845f; return {mem.put<float>(a), mem.put<float>(b)}; }

// Working memory that all parts share, for at most `most` tokens.
struct Room {
    sycl::queue& q; Memory mem; Carrier way; int most; float *x, *xs, *zero, *one, *back; int8_t* z; half *y, *a, *qs, *ks; bf16* vs;
    Room(sycl::queue& queue, int tokens) : q(queue), mem(queue), way(queue), most(pad(tokens)) { const size_t S = size_t(most); x = mem.dev<float>(S * WIDE); xs = mem.dev<float>(S); z = mem.dev<int8_t>(S * DEEP * 2); y = mem.dev<half>(S * DEEP); a = mem.dev<half>(S * QW); qs = mem.dev<half>(S * QW); ks = mem.dev<half>(S * VW); vs = mem.dev<bf16>(S * VW);
        zero = mem.put<float>(std::vector<float>(DEEP, 0.0f)); one = mem.put<float>(std::vector<float>(DEEP, 1.0f)); back = mem.put<float>(std::vector<float>(DEEP, BACK)); }
    void rows(const float* v, int n, int T, int K, half* to) { std::vector<sycl::half> h(size_t(T) * K, sycl::half(0.0f)); for (size_t i = 0; i < size_t(n) * K; i++) h[i] = v[i]; way.up(h.data(), to, h.size() * 2); }
    std::vector<float> read(const half* p, size_t n) { std::vector<sycl::half> h(n); way.down(p, h.data(), n * 2); std::vector<float> v(n); for (size_t i = 0; i < n; i++) { v[i] = h[i]; if (!std::isfinite(v[i])) throw std::runtime_error("a value went beyond fp16's range"); } return v; }
};

// Plain layers one after the other: attention and feed-forward, each behind its norm.
template <int K, bool NORM, class In> void feed(Room& R, bool wide, const In* x, const float* mul, const float* add, int T) { if (wide) lay<K, NORM, In>(R.q, x, mul, add, T, reinterpret_cast<half*>(R.z)); else quantize<K, NORM, In>(R.q, x, mul, add, T, R.z, R.xs); }
template <int K, Tail F> void multiply(Room& R, const Big& m, int T, void* out, const float* gate = nullptr) { if (m.s) matrix<K, F>(R.q, static_cast<const int8_t*>(m.w), m.s, m.N, R.z, R.xs, T, out, gate); else matrix16<K, F>(R.q, static_cast<const half*>(m.w), m.N, reinterpret_cast<const half*>(R.z), T, out, gate); }
template <int D, int FF> class Stack {
public:
    struct Layer { float *n1, *n2; Big qkv, o, up, down; Heads h; };
    const bool wide; std::vector<Layer> layers; std::vector<float> last;  // last: the norm behind the layers
    Stack(Memory& mem, const SafeTensors& f, const std::string& p, int count, bool wide_) : wide(wide_) {
        for (int i = 0; i < count; i++) { const std::string l = p + "layers." + std::to_string(i) + ".", a = l + "self_attn."; Layer y; y.n1 = mem.put<float>(checked(f, l + "input_layernorm.weight", D)); y.n2 = mem.put<float>(checked(f, l + "post_attention_layernorm.weight", D));
            y.qkv = big_matrix(mem, f, {{a + "q_proj", QW}, {a + "k_proj", VW}, {a + "v_proj", VW}}, D, wide); y.o = big_matrix(mem, f, {{a + "o_proj", D}}, QW, wide); y.up = big_matrix(mem, f, {{l + "mlp.up_proj", FF}, {l + "mlp.gate_proj", FF}}, D, wide, true); y.down = big_matrix(mem, f, {{l + "mlp.down_proj", D}}, FF, wide); y.h = head_norms(mem, f, a); layers.push_back(y); }
        last = checked(f, p + "norm.weight", D); norm_ = mem.put<float>(last);
    }
    // R.x: [T][D], of which n rows are real. even, odd: what the layers with even and odd numbers see. keep(i): where layer i leaves its keys and values, if not in R.
    struct Kept { half* k; bf16* v; int room; };
    void run(Room& R, int n, const float* turn, See even, See odd, const std::function<Kept(int)>& keep = {}) const {
        auto& q = R.q; const int T = pad(n);
        for (size_t i = 0; i < layers.size(); i++) { auto& l = layers[i]; const Kept c = keep ? keep(int(i)) : Kept{R.ks, R.vs, T};
            feed<D, true, float>(R, wide, R.x, l.n1, R.zero, T); multiply<D, Tail::Store>(R, l.qkv, T, R.y); queries(q, R.y, QW + 2 * VW, l.h.q, turn, T, R.qs); keys(q, R.y + QW, QW + 2 * VW, l.h.k, turn, T, c.room, c.k, c.v);
            attention(q, R.qs, T, c.k, c.v, n, c.room, i % 2 ? odd : even, R.a); feed<QW, false, half>(R, wide, R.a, nullptr, nullptr, T); multiply<QW, Tail::Add>(R, l.o, T, R.x, R.one);
            feed<D, true, float>(R, wide, R.x, l.n2, R.zero, T); multiply<D, Tail::Swish>(R, l.up, T, R.y); feed<FF, false, half>(R, wide, R.y, nullptr, nullptr, T); multiply<FF, Tail::Add>(R, l.down, T, R.x, R.back); }
    }
    void finish(Room& R, int T, half* to) const { to_half<true>(R.q, R.x, norm_, nullptr, D, T, to); }
    float* norm() const { return norm_; }
private:
    float* norm_;
};

// Qwen3-Embedding-0.6B: one row of 1024 per token of a text. The lyrics take only its table of words.
class Reader {
public:
    Reader(sycl::queue& q, const std::string& path) : mem_(q), f_(path) { f_.prefix = f_.find("embed_tokens.weight") ? "" : "model."; auto* t = f_.find("embed_tokens.weight"); if (!t || t->dims.size() != 2 || t->dims[1] != 1024 || !f_.find("layers.27.mlp.up_proj.weight")) throw std::runtime_error(path + " is not Qwen3-Embedding-0.6B"); vocab_ = int(t->dims[0]); type_ = t->type; if (type_ != "BF16" && type_ != "F16") throw std::runtime_error(path + " is neither bf16 nor fp16"); stack_ = std::make_unique<Stack<1024, 3072>>(mem_, f_, "", 28, true); }
    size_t vram() const { return mem_.used; }
    std::vector<float> words(const std::vector<int>& ids) const { std::vector<float> o(ids.size() * 1024); std::vector<uint16_t> h(1024); auto& t = f_.at("embed_tokens.weight");
        for (size_t i = 0; i < ids.size(); i++) { if (ids[i] < 0 || ids[i] >= vocab_) throw std::runtime_error("a token beyond the vocabulary"); f_.read(t, h.data(), uint64_t(ids[i]) * 2048, 2048); for (int k = 0; k < 1024; k++) { const uint32_t u = uint32_t(h[k]) << 16; if (type_ == "BF16") std::memcpy(&o[i * 1024 + k], &u, 4); else o[i * 1024 + k] = half_value(h[k]); } } return o; }
    std::vector<float> run(Room& R, const std::vector<int>& ids) const { const int n = int(ids.size()), T = pad(n); if (n < 1 || T > R.most) throw std::runtime_error("the description is empty or too long"); auto x = words(ids); x.resize(size_t(T) * 1024, 0.0f); R.way.up(x.data(), R.x, x.size() * 4);
        Memory m(R.q); stack_->run(R, n, R.way.put<float>(m, rope(T)), See::Past, See::Past); stack_->finish(R, T, R.y); return R.read(R.y, size_t(n) * 1024); }
private:
    Memory mem_; SafeTensors f_; int vocab_; std::string type_; std::unique_ptr<Stack<1024, 3072>> stack_;
};

// What a song is made from: the condition's keys and values for every layer of the large model.
struct Song { int n = 0; std::unique_ptr<Memory> mem; std::vector<half*> k; std::vector<bf16*> v; };

class Engine {
    struct Layer { std::vector<float> n1, n2, table; float* nc; Big qkv, o, cq, ckv, co, up, down; Heads h, ch; };
public:
    Engine(sycl::queue& q, const std::string& path) : q_(q), mem_(q), way_(q), f_(path) {
        if (!f_.find("decoder.layers.23.mlp.up_proj.weight") || f_.find("decoder.layers.24.mlp.up_proj.weight") || f_.at("decoder.proj_in.1.weight").dims != std::vector<uint64_t>{WIDE, 192, 2}) throw std::runtime_error(path + " is not an ACE-Step 1.5 music model");
        for (int i = 0; i < LAYERS; i++) { const std::string p = "decoder.layers." + std::to_string(i) + ".", a = p + "self_attn.", c = p + "cross_attn."; Layer l; l.n1 = checked(f_, p + "self_attn_norm.weight", WIDE); l.n2 = checked(f_, p + "mlp_norm.weight", WIDE); l.table = checked(f_, p + "scale_shift_table", 6 * WIDE); l.nc = mem_.put<float>(checked(f_, p + "cross_attn_norm.weight", WIDE));
            l.qkv = big_matrix(mem_, f_, {{a + "q_proj", QW}, {a + "k_proj", VW}, {a + "v_proj", VW}}, WIDE, true); l.o = big_matrix(mem_, f_, {{a + "o_proj", WIDE}}, QW, true); l.cq = big_matrix(mem_, f_, {{c + "q_proj", QW}}, WIDE, true); l.ckv = big_matrix(mem_, f_, {{c + "k_proj", VW}, {c + "v_proj", VW}}, WIDE, true); l.co = big_matrix(mem_, f_, {{c + "o_proj", WIDE}}, QW, true);
            l.up = big_matrix(mem_, f_, {{p + "mlp.up_proj", DEEP}, {p + "mlp.gate_proj", DEEP}}, WIDE, true, true); l.down = big_matrix(mem_, f_, {{p + "mlp.down_proj", WIDE}}, DEEP, true); l.h = head_norms(mem_, f_, a); l.ch = head_norms(mem_, f_, c); layers_.push_back(std::move(l)); }
        // The way in is a matrix over two rows at once, the way out one that makes two.
        { auto w = checked(f_, "decoder.proj_in.1.weight", size_t(WIDE) * 384); std::vector<float> m(w.size()); for (size_t n = 0; n < WIDE; n++) for (size_t c = 0; c < 192; c++) for (size_t j = 0; j < 2; j++) m[n * 384 + j * 192 + c] = w[(n * 192 + c) * 2 + j]; in_ = half_matrix(mem_, m, checked(f_, "decoder.proj_in.1.bias", WIDE), WIDE, 384); }
        { auto w = checked(f_, "decoder.proj_out.1.weight", size_t(WIDE) * 128), b = checked(f_, "decoder.proj_out.1.bias", CH); std::vector<float> m(w.size()); for (size_t k = 0; k < WIDE; k++) for (size_t c = 0; c < CH; c++) for (size_t j = 0; j < 2; j++) m[(j * CH + c) * WIDE + k] = w[(k * CH + c) * 2 + j]; b.insert(b.end(), b.begin(), b.begin() + CH); out_ = half_matrix(mem_, m, b, 128, WIDE); }
        cond_ = half_matrix(mem_, f_, "decoder.condition_embedder", WIDE, WIDE); out_norm_ = checked(f_, "decoder.norm_out.weight", WIDE); out_table_ = checked(f_, "decoder.scale_shift_table", 2 * WIDE);
        text_ = half_matrix(mem_, f_, "encoder.text_projector", WIDE, 1024, false); lyric_ = half_matrix(mem_, f_, "encoder.lyric_encoder.embed_tokens", WIDE, 1024); timbre_ = half_matrix(mem_, f_, "encoder.timbre_encoder.embed_tokens", WIDE, CH);
        lyrics_ = std::make_unique<Wide>(mem_, f_, "encoder.lyric_encoder.", 8, true); timbres_ = std::make_unique<Wide>(mem_, f_, "encoder.timbre_encoder.", 4, true);
        code_in_ = half_matrix(mem_, f_, "detokenizer.embed_tokens", WIDE, WIDE); code_out_ = half_matrix(mem_, f_, "detokenizer.proj_out", CH, WIDE); codes_ = std::make_unique<Wide>(mem_, f_, "detokenizer.", 2, true); fives_ = checked(f_, "detokenizer.special_tokens", 5 * WIDE); fsq_ = checked(f_, "tokenizer.quantizer.project_out.weight", size_t(WIDE) * 6); fsq_bias_ = checked(f_, "tokenizer.quantizer.project_out.bias", WIDE);
        q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used; }
    // The planner's codes as rows of music, five for each, [5 n][64].
    std::vector<float> decode(Room& R, const std::vector<int>& codes) const {
        std::vector<float> out; const int most = R.most / 5 / 128 * 128;
        for (size_t at = 0; at < codes.size(); at += most) { const int n = int(std::min<size_t>(most, codes.size() - at)), T = pad(5 * n); std::vector<float> x(size_t(pad(n)) * WIDE, 0.0f); for (int i = 0; i < n; i++) spell(codes[at + i], &x[size_t(i) * WIDE]);
            R.rows(x.data(), n, pad(n), WIDE, R.a); dense<Out::Float>(q_, code_in_.w, code_in_.b, R.a, WIDE, WIDE, pad(n), R.x); std::vector<float> y(size_t(n) * WIDE), z(size_t(T) * WIDE, 0.0f); R.way.down(R.x, y.data(), y.size() * 4);
            for (int i = 0; i < n; i++) for (int j = 0; j < 5; j++) for (int k = 0; k < WIDE; k++) z[(size_t(i) * 5 + j) * WIDE + k] = y[size_t(i) * WIDE + k] + fives_[j * WIDE + k];
            R.way.up(z.data(), R.x, z.size() * 4); Memory m(q_); codes_->run(R, 5 * n, R.way.put<float>(m, rope(T, 5)), See::Five, See::Five); codes_->finish(R, T, R.a); dense<Out::Half>(q_, code_out_.w, code_out_.b, R.a, WIDE, CH, T, R.y); auto o = R.read(R.y, size_t(5 * n) * CH); out.insert(out.end(), o.begin(), o.end()); }
        return out;
    }
    // One code as the quantizer's six numbers (8, 8, 8, 5, 5 and 5 levels from -1 to 1) and through its matrix.
    void spell(int code, float* to) const { if (code < 0 || code >= 64000) throw std::runtime_error("a code beyond 64000"); constexpr int L[6] = {8, 8, 8, 5, 5, 5}; float v[6]; for (int i = 0; i < 6; i++) { v[i] = float(code % L[i]) * 2 / float(L[i] - 1) - 1; code /= L[i]; } for (int k = 0; k < WIDE; k++) { float s = fsq_bias_[k]; for (int i = 0; i < 6; i++) s += fsq_[size_t(k) * 6 + i] * v[i]; to[k] = s; } }
    // The condition's rows, [n][2048]: lyrics, one row for the timbre of a recording of 30 seconds (750 rows of 64), and the description.
    std::vector<float> condition(Room& R, const std::vector<float>& text, const std::vector<float>& lyric, const std::vector<float>& recording) const {
        auto part = [&](const Fp16& in, const Wide& s, const std::vector<float>& v, int K, int keep) { const int n = int(v.size() / K), T = pad(n); if (T > R.most) throw std::runtime_error("the lyrics are too long"); R.rows(v.data(), n, T, K, R.a); dense<Out::Float>(q_, in.w, in.b, R.a, K, WIDE, T, R.x); Memory m(q_); s.run(R, n, R.way.put<float>(m, rope(T)), See::Near, See::All); s.finish(R, T, R.a); return R.read(R.a, size_t(keep ? keep : n) * WIDE); };
        auto rows = part(lyric_, *lyrics_, lyric, 1024, 0), t = part(timbre_, *timbres_, recording, CH, 1); rows.insert(rows.end(), t.begin(), t.end()); const int n = int(text.size() / 1024), T = pad(n); R.rows(text.data(), n, T, 1024, R.a); dense<Out::Half>(q_, text_.w, nullptr, R.a, 1024, WIDE, T, R.y); auto o = R.read(R.y, size_t(n) * WIDE); rows.insert(rows.end(), o.begin(), o.end()); return rows;
    }
    Song song(Room& R, const std::vector<float>& rows) const {
        Song s; s.n = int(rows.size() / WIDE); const int T = pad(s.n); if (T > R.most) throw std::runtime_error("the lyrics and the description are too long"); s.mem = std::make_unique<Memory>(q_); R.rows(rows.data(), s.n, T, WIDE, R.a); dense<Out::Float>(q_, cond_.w, cond_.b, R.a, WIDE, WIDE, T, R.x); feed<WIDE, false, float>(R, true, R.x, nullptr, nullptr, T);
        for (auto& l : layers_) { multiply<WIDE, Tail::Store>(R, l.ckv, T, R.y); s.k.push_back(s.mem->dev<half>(size_t(T) * VW)); s.v.push_back(s.mem->dev<bf16>(size_t(T) * VW)); keys(q_, R.y, 2 * VW, l.ch.k, nullptr, T, T, s.k.back(), s.v.back()); }
        q_.wait_and_throw(); return s;
    }
    // The shifts, scales and gates for the times (0 .. 1) of all steps to come, [step][layer][6 rows], then the two of the way out.
    void times(const std::vector<float>& t) {
        const auto a = embed("decoder.time_embed", t), b = embed("decoder.time_embed_r", std::vector<float>(t.size(), 0.0f)); std::vector<float> o(t.size() * STEP);
        spread(t.size(), [&](size_t s) { float* p = &o[s * STEP]; const float *e = &a[s * 7 * WIDE], *r = &b[s * 7 * WIDE];
            for (auto& l : layers_) { auto m = [&](int i, int k) { return l.table[i * WIDE + k] + e[(i + 1) * WIDE + k] + r[(i + 1) * WIDE + k]; }; for (int k = 0; k < WIDE; k++) { p[k] = l.n1[k] * (1 + m(1, k)); p[WIDE + k] = m(0, k); p[2 * WIDE + k] = m(2, k); p[3 * WIDE + k] = l.n2[k] * (1 + m(4, k)); p[4 * WIDE + k] = m(3, k); p[5 * WIDE + k] = m(5, k) * BACK; } p += 6 * WIDE; }
            for (int k = 0; k < WIDE; k++) { const float v = e[k] + r[k]; p[k] = out_norm_[k] * (1 + out_table_[WIDE + k] + v); p[WIDE + k] = out_table_[k] + v; } });
        turns_ = std::make_unique<Memory>(q_); turn_ = way_.put<float>(*turns_, o); steps_ = t.size();
    }
    void length(int rows) { place_ = std::make_unique<Memory>(q_); rope_ = way_.put<float>(*place_, rope(pad((rows + 1) / 2))); rows_ = rows; }
    // context: [rows][128], the sketch and the mask. x, out: [rows][64].
    void step(Room& R, const std::vector<float>& context, const std::vector<float>& x, const Song& s, size_t which, std::vector<float>& out) const {
        const int n = (rows_ + 1) / 2, T = pad(n); if (T > R.most || which >= steps_) throw std::runtime_error("the song is longer than there is room for"); std::vector<sycl::half> in(size_t(T) * 384, sycl::half(0.0f)); for (int r = 0; r < rows_; r++) { auto* p = &in[size_t(r) * 192]; for (int k = 0; k < 128; k++) p[k] = context[size_t(r) * 128 + k]; for (int k = 0; k < CH; k++) p[128 + k] = x[size_t(r) * CH + k]; }
        R.way.up(in.data(), R.a, in.size() * 2); dense<Out::Float>(q_, in_.w, in_.b, R.a, 384, WIDE, T, R.x); const float* m = turn_ + which * STEP;
        for (int i = 0; i < LAYERS; i++, m += 6 * WIDE) { auto& l = layers_[i];
            feed<WIDE, true, float>(R, true, R.x, m, m + WIDE, T); multiply<WIDE, Tail::Store>(R, l.qkv, T, R.y); queries(q_, R.y, QW + 2 * VW, l.h.q, rope_, T, R.qs); keys(q_, R.y + QW, QW + 2 * VW, l.h.k, rope_, T, T, R.ks, R.vs);
            attention(q_, R.qs, T, R.ks, R.vs, n, T, i % 2 ? See::All : See::Near, R.a); feed<QW, false, half>(R, true, R.a, nullptr, nullptr, T); multiply<QW, Tail::Add>(R, l.o, T, R.x, m + 2 * WIDE);
            feed<WIDE, true, float>(R, true, R.x, l.nc, R.zero, T); multiply<WIDE, Tail::Store>(R, l.cq, T, R.y); queries(q_, R.y, QW, l.ch.q, nullptr, T, R.qs); attention(q_, R.qs, T, s.k[i], s.v[i], s.n, pad(s.n), See::All, R.a); feed<QW, false, half>(R, true, R.a, nullptr, nullptr, T); multiply<QW, Tail::Add>(R, l.co, T, R.x, R.one);
            feed<WIDE, true, float>(R, true, R.x, m + 3 * WIDE, m + 4 * WIDE, T); multiply<WIDE, Tail::Swish>(R, l.up, T, R.y); feed<DEEP, false, half>(R, true, R.y, nullptr, nullptr, T); multiply<DEEP, Tail::Add>(R, l.down, T, R.x, m + 5 * WIDE); }
        to_half<true>(q_, R.x, m, m + WIDE, WIDE, T, R.a); dense<Out::Float>(q_, out_.w, out_.b, R.a, WIDE, 128, T, R.y); out.resize(size_t(rows_) * CH); R.way.down(R.y, out.data(), out.size() * 4);
        for (size_t i = 0; i < out.size(); i += 61) if (!std::isfinite(out[i])) throw std::runtime_error("the music model met a value that is not a number");
    }
private:
    using Wide = Stack<WIDE, DEEP>; static constexpr size_t STEP = size_t(LAYERS) * 6 * WIDE + 2 * WIDE;
    // [time][7 rows]: the time's own row, then the six for the layers.
    std::vector<float> embed(const std::string& p, const std::vector<float>& t) const {
        const auto w1 = checked(f_, p + ".linear_1.weight", size_t(WIDE) * 256), b1 = checked(f_, p + ".linear_1.bias", WIDE), w2 = checked(f_, p + ".linear_2.weight", size_t(WIDE) * WIDE), b2 = checked(f_, p + ".linear_2.bias", WIDE), w3 = checked(f_, p + ".time_proj.weight", size_t(6 * WIDE) * WIDE), b3 = checked(f_, p + ".time_proj.bias", 6 * WIDE); std::vector<float> o(t.size() * 7 * WIDE);
        auto mul = [](const std::vector<float>& w, const std::vector<float>& b, const float* x, size_t N, size_t K, float* y) { for (size_t n = 0; n < N; n++) {
#pragma clang fp reassociate(on) contract(fast)
                float s = 0; const float* r = &w[n * K]; for (size_t k = 0; k < K; k++) s += r[k] * x[k]; y[n] = s + b[n]; } }; auto swish = [](float v) { return v / (1 + std::exp(-v)); };
        spread(t.size(), [&](size_t i) { std::vector<float> f(256), y(WIDE); float* e = &o[i * 7 * WIDE]; for (int j = 0; j < 128; j++) { const double a = double(t[i]) * 1000.0 * std::pow(10000.0, -j / 128.0); f[j] = float(std::cos(a)); f[128 + j] = float(std::sin(a)); } mul(w1, b1, f.data(), WIDE, 256, y.data()); for (auto& v : y) v = swish(v); mul(w2, b2, y.data(), WIDE, WIDE, e); for (int k = 0; k < WIDE; k++) y[k] = swish(e[k]); mul(w3, b3, y.data(), 6 * WIDE, WIDE, e + WIDE); });
        return o;
    }
    sycl::queue& q_; Memory mem_; Carrier way_; SafeTensors f_; std::vector<Layer> layers_; Fp16 in_, out_, cond_, text_, lyric_, timbre_, code_in_, code_out_; std::vector<float> out_norm_, out_table_, fives_, fsq_, fsq_bias_; std::unique_ptr<Wide> lyrics_, timbres_, codes_; std::unique_ptr<Memory> turns_, place_; float *turn_ = nullptr, *rope_ = nullptr; size_t steps_ = 0; int rows_ = 0;
};
} // namespace b4a::ace
