// Qwen3-TTS: the parts that run on the processor whatever the large ones run on. The table of words and of codes, the first part of the sound decoder (codes to 50 rows a second, a narrow
// transformer), and the two listeners that voice cloning needs: one turns a recording into codes, the other into one row that says who speaks.
// The forward passes follow Qwen3-TTS (modeling_qwen3_tts.py, modeling_qwen3_tts_tokenizer_v2.py) and transformers' Mimi, all Apache-2.0. The code is our own.
#pragma once
#include <complex>
#include "cpu_moss.hpp"
#include "host_ace.hpp"

namespace b4a::tts {
using ace::checked; using moss::cpu::Threads; using moss::cpu::Floats; using Rows = std::vector<float>;
constexpr int BOOKS = 16, CODE = 2048, FRONT = 1024, GROW = 4, RATE = 24000, HOP = 1920, WORDS = 2048, FD = 1024;  // 12.5 frames a second of 16 codes each; the front makes 4 rows of 1024 from a frame

// A matrix with its bias, or a convolution over K places: its inputs stand one after the other.
struct Linear { Floats w; Rows b; size_t in = 0;
    Rows run(Threads& th, const float* x, size_t n, size_t stride = 0) const { if (!stride) stride = w.K; Rows o(n * w.N); constexpr size_t M = 12, P = 256; const size_t a = (n + M - 1) / M, p = (w.N + P - 1) / P;
        auto part = [&](size_t j) { const size_t t = j / p * M, m = std::min(M, n - t), r = j % p * P, k = std::min(P, w.N - r); float* to = &o[t * w.N + r]; moss::cpu::multiply(m, w.K, x + t * stride, stride, &w.w[r * w.K], k, to, w.N, false); if (!b.empty()) for (size_t i = 0; i < m; i++) for (size_t c = 0; c < k; c++) to[i * w.N + c] += b[r + c]; };
        if (n * w.N * w.K < 200000) for (size_t j = 0; j < a * p; j++) part(j); else th.run(a * p, part); return o; }
    Rows run(Threads& th, const Rows& x) const { return run(th, x.data(), x.size() / w.K); } };
inline Linear linear(const SafeTensors& f, const std::string& n, size_t N, size_t K, bool bias = true) { return {moss::cpu::pack_floats(checked(f, n + ".weight", N * K).data(), N, K), bias ? checked(f, n + ".bias", N) : Rows(), K}; }
inline Linear places(const SafeTensors& f, const std::string& n, size_t N, size_t C, size_t K, bool bias = true) { const auto w = checked(f, n + ".weight", N * C * K); Rows m(w.size()); for (size_t r = 0; r < N; r++) for (size_t c = 0; c < C; c++) for (size_t k = 0; k < K; k++) m[(r * K + k) * C + c] = w[(r * C + c) * K + k]; return {moss::cpu::pack_floats(m.data(), N, K * C), bias ? checked(f, n + ".bias", N) : Rows(), C}; }
inline void gelu(Rows& x) { for (auto& v : x) v = 0.5f * v * (1 + std::erf(v * 0.70710678118654752f)); }
inline void plus(Rows& x, const Rows& y) { for (size_t i = 0; i < x.size(); i++) x[i] += y[i]; }
inline void normal(const float* x, const Rows& w, const Rows& b, float* o, float eps) { const size_t n = w.size(); double m = 0, s = 0; for (size_t i = 0; i < n; i++) m += x[i]; m /= double(n); for (size_t i = 0; i < n; i++) s += (x[i] - m) * (x[i] - m); const double r = 1 / std::sqrt(s / double(n) + eps); for (size_t i = 0; i < n; i++) o[i] = float((x[i] - m) * r) * w[i] + b[i]; }  // LayerNorm
inline Rows codebook(const SafeTensors& f, const std::string& p, const char* sum) { auto e = checked(f, p + sum, size_t(CODE) * 256); const auto u = checked(f, p + "cluster_usage", CODE); for (size_t i = 0; i < CODE; i++) for (size_t k = 0; k < 256; k++) e[i * 256 + k] /= std::max(u[i], 1e-5f); return e; }

// Attention of narrow layers without tricks: each token sees itself and the WINDOW - 1 before it. k and v hold all tokens so far.
struct Narrow { std::vector<float> k, v;
    static constexpr int HD = 64;
    Rows run(Threads& th, Rows q, Rows key, Rows val, size_t first, int heads, int window) { const size_t D = size_t(heads) * HD, n = q.size() / D; static const std::vector<float> f = [] { std::vector<float> v(32); for (int i = 0; i < 32; i++) v[i] = float(std::pow(10000.0, -i / 32.0)); return v; }();
        for (size_t t = 0; t < n; t++) { float co[32], si[32]; for (int i = 0; i < 32; i++) { const double a = double(first + t) * f[i]; co[i] = float(std::cos(a)); si[i] = float(std::sin(a)); } for (int h = 0; h < heads; h++) { moss::cpu::turn(&q[t * D + h * HD], co, si, 32); moss::cpu::turn(&key[t * D + h * HD], co, si, 32); } }
        k.insert(k.end(), key.begin(), key.end()); v.insert(v.end(), val.begin(), val.end()); const size_t have = k.size() / D, base = first + n - have; Rows o(n * D, 0.0f);  // base: the first token that is kept
        auto one = [&](size_t t) { const size_t at = first + t, lo = std::max(base, at + 1 > size_t(window) ? at + 1 - size_t(window) : 0); std::vector<float> s(at - lo + 1); for (int h = 0; h < heads; h++) { const float* x = &q[t * D + h * HD]; float top = -1e30f; for (size_t i = lo; i <= at; i++) top = std::max(top, s[i - lo] = moss::cpu::dot(x, &k[(i - base) * D + h * HD], HD) * 0.125f); double sum = 0; for (auto& e : s) sum += e = std::exp(e - top); for (size_t i = lo; i <= at; i++) moss::cpu::scale_add(&o[t * D + h * HD], 1.0f, &v[(i - base) * D + h * HD], float(s[i - lo] / sum), HD); } };
        if (n < 4) for (size_t t = 0; t < n; t++) one(t); else th.run(n, one);
        if (have > size_t(window)) { const size_t cut = (have - size_t(window)) * D; k.erase(k.begin(), k.begin() + ptrdiff_t(cut)); v.erase(v.begin(), v.begin() + ptrdiff_t(cut)); } return o; } };

// From codes to the rows the convolutions of the sound decoder start from. It only looks back, so speech can be turned into rows while it is being made: State is what must be remembered.
class Front {
    struct Layer { Rows n1, n2, s1, s2; Linear q, k, v, o, up, gate, down; }; struct Step { Linear a, b, up, down; Rows deep, deep_b, norm, norm_b, gamma; };
public:
    static constexpr int D = 512, W = 1024, WINDOW = 72;
    struct State { size_t n = 0; Rows before = Rows(2 * D, 0.0f), tail[2] = {Rows(6 * W, 0.0f), Rows(6 * W, 0.0f)}; Narrow past[8]; };
    Front(const SafeTensors& f, Threads& th) : th_(th) {
        const std::string q = "decoder.quantizer.", p = "decoder.pre_transformer."; books_.push_back(codebook(f, q + "rvq_first.vq.layers.0._codebook.", "embedding_sum")); for (int i = 0; i < 15; i++) books_.push_back(codebook(f, q + "rvq_rest.vq.layers." + std::to_string(i) + "._codebook.", "embedding_sum")); first_ = linear(f, q + "rvq_first.output_proj", D, 256, false); rest_ = linear(f, q + "rvq_rest.output_proj", D, 256, false);
        conv_ = places(f, "decoder.pre_conv.conv", W, D, 3); in_ = linear(f, p + "input_proj", D, W); out_ = linear(f, p + "output_proj", W, D); norm_ = checked(f, p + "norm.weight", D);
        for (int i = 0; i < 8; i++) { const std::string l = p + "layers." + std::to_string(i) + ".", a = l + "self_attn.", m = l + "mlp."; layers_.push_back({checked(f, l + "input_layernorm.weight", D), checked(f, l + "post_attention_layernorm.weight", D), checked(f, l + "self_attn_layer_scale.scale", D), checked(f, l + "mlp_layer_scale.scale", D), linear(f, a + "q_proj", W, D, false), linear(f, a + "k_proj", W, D, false), linear(f, a + "v_proj", W, D, false), linear(f, a + "o_proj", D, W, false), linear(f, m + "up_proj", W, D, false), linear(f, m + "gate_proj", W, D, false), linear(f, m + "down_proj", D, W, false)}); }
        for (int i = 0; i < 2; i++) { const std::string u = "decoder.upsample." + std::to_string(i) + ".", c = u + "1."; const auto w = checked(f, u + "0.conv.weight", size_t(W) * W * 2), b = checked(f, u + "0.conv.bias", W); Step s; for (int r = 0; r < 2; r++) { Rows m(size_t(W) * W); for (size_t k = 0; k < W; k++) for (size_t o = 0; o < W; o++) m[o * W + k] = w[(k * W + o) * 2 + r]; (r ? s.b : s.a) = {moss::cpu::pack_floats(m.data(), W, W), b, W}; }
            s.deep = checked(f, c + "dwconv.conv.weight", W * 7); s.deep_b = checked(f, c + "dwconv.conv.bias", W); s.norm = checked(f, c + "norm.weight", W); s.norm_b = checked(f, c + "norm.bias", W); s.gamma = checked(f, c + "gamma", W); s.up = linear(f, c + "pwconv1", 4 * W, W); s.down = linear(f, c + "pwconv2", W, 4 * W); steps_.push_back(std::move(s)); }
    }
    // codes: [n][16], the frames after those that `s` has seen. Gives [4 n][1024]. rows: for checks, the codes' own rows.
    Rows run(State& s, const int* codes, size_t n, Rows* rows = nullptr) const {
        Rows a(n * 256), b(n * 256, 0.0f); for (size_t t = 0; t < n; t++) for (int i = 0; i < BOOKS; i++) { const int c = codes[t * BOOKS + i]; if (c < 0 || c >= CODE) throw std::runtime_error("a sound code beyond 2047"); const float* e = &books_[i][size_t(c) * 256]; float* to = i ? &b[t * 256] : &a[t * 256]; for (int k = 0; k < 256; k++) to[k] = i ? to[k] + e[k] : e[k]; }
        auto h = first_.run(th_, a); plus(h, rest_.run(th_, b)); if (rows) *rows = h; h.insert(h.begin(), s.before.begin(), s.before.end()); s.before.assign(h.end() - 2 * D, h.end()); auto x = in_.run(th_, conv_.run(th_, h.data(), n, D)); Rows y(n * D);
        for (size_t i = 0; i < layers_.size(); i++) { auto& l = layers_[i]; for (size_t t = 0; t < n; t++) moss::cpu::unit(&x[t * D], l.n1.data(), nullptr, &y[t * D], D, 1e-5f); auto o = l.o.run(th_, s.past[i].run(th_, l.q.run(th_, y), l.k.run(th_, y), l.v.run(th_, y), s.n, 16, WINDOW)); for (size_t t = 0; t < n; t++) moss::cpu::add_times(&x[t * D], &o[t * D], l.s1.data(), D);
            for (size_t t = 0; t < n; t++) moss::cpu::unit(&x[t * D], l.n2.data(), nullptr, &y[t * D], D, 1e-5f); auto u = l.up.run(th_, y), g = l.gate.run(th_, y); moss::cpu::silu(g.data(), g.size()); moss::cpu::times(u.data(), g.data(), u.size()); o = l.down.run(th_, u); for (size_t t = 0; t < n; t++) moss::cpu::add_times(&x[t * D], &o[t * D], l.s2.data(), D); }
        s.n += n; for (size_t t = 0; t < n; t++) moss::cpu::unit(&x[t * D], norm_.data(), nullptr, &y[t * D], D, 1e-5f); x = out_.run(th_, y);
        for (int i = 0; i < 2; i++) { auto& u = steps_[i]; const auto even = u.a.run(th_, x), odd = u.b.run(th_, x); const size_t m = even.size() / W * 2; Rows z((m + 6) * W); std::copy(s.tail[i].begin(), s.tail[i].end(), z.begin()); for (size_t t = 0; t < m; t++) std::copy_n(&(t % 2 ? odd : even)[t / 2 * W], W, &z[(t + 6) * W]); s.tail[i].assign(z.end() - 6 * W, z.end());
            Rows v(m * W); auto deep = [&](size_t t) { Rows d = u.deep_b; for (int p = 0; p < 7; p++) { const float* e = &z[(t + p) * W]; for (size_t c = 0; c < W; c++) d[c] += e[c] * u.deep[c * 7 + p]; } normal(d.data(), u.norm, u.norm_b, &v[t * W], 1e-6f); }; th_.run(m, deep); v = u.up.run(th_, v); th_.run(m, [&](size_t t) { for (size_t c = t * 4 * W; c < (t + 1) * 4 * W; c++) v[c] = 0.5f * v[c] * (1 + std::erf(v[c] * 0.70710678118654752f)); }); v = u.down.run(th_, v);
            x.assign(z.begin() + 6 * W, z.end()); for (size_t t = 0; t < m; t++) moss::cpu::add_times(&x[t * W], &v[t * W], u.gamma.data(), W); }
        return x;
    }
private:
    Threads& th_; std::vector<Rows> books_; Linear first_, rest_, conv_, in_, out_; Rows norm_; std::vector<Layer> layers_; std::vector<Step> steps_;
};

// A recording as codes: the encoder of the same tokenizer, Mimi's. sound: 24,000 values a second.
class Listener {
    struct Layer { Rows n1, b1, n2, b2, s1, s2; Linear q, k, v, o, up, down; };
public:
    Listener(const SafeTensors& f, Threads& th) : th_(th) {
        const std::string e = "encoder.encoder.layers.", p = "encoder.encoder_transformer.layers.", r = "encoder.quantizer."; in_ = places(f, e + "0.conv", 64, 1, 7); int C = 64, at = 1; for (int s : STRIDE) { a_.push_back(places(f, e + std::to_string(at) + ".block.1.conv", size_t(C) / 2, size_t(C), 3)); b_.push_back(places(f, e + std::to_string(at) + ".block.3.conv", size_t(C), size_t(C) / 2, 1)); down_.push_back(places(f, e + std::to_string(at + 2) + ".conv", size_t(C) * 2, size_t(C), size_t(s) * 2)); C *= 2; at += 3; }
        out_ = places(f, e + std::to_string(at + 1) + ".conv", 512, 1024, 3); half_ = places(f, "encoder.downsample.conv", 512, 512, 4, false);
        for (int i = 0; i < 8; i++) { const std::string l = p + std::to_string(i) + ".", a = l + "self_attn."; layers_.push_back({checked(f, l + "input_layernorm.weight", 512), checked(f, l + "input_layernorm.bias", 512), checked(f, l + "post_attention_layernorm.weight", 512), checked(f, l + "post_attention_layernorm.bias", 512), checked(f, l + "self_attn_layer_scale.scale", 512), checked(f, l + "mlp_layer_scale.scale", 512), linear(f, a + "q_proj", 512, 512, false), linear(f, a + "k_proj", 512, 512, false), linear(f, a + "v_proj", 512, 512, false), linear(f, a + "o_proj", 512, 512, false), linear(f, l + "mlp.fc1", 2048, 512, false), linear(f, l + "mlp.fc2", 512, 2048, false)}); }
        const std::string s = r + "semantic_residual_vector_quantizer.", c = r + "acoustic_residual_vector_quantizer."; to_[0] = linear(f, s + "input_proj", 256, 512, false); to_[1] = linear(f, c + "input_proj", 256, 512, false); books_.push_back(codebook(f, s + "layers.0.codebook.", "embed_sum")); for (int i = 0; i < 15; i++) books_.push_back(codebook(f, c + "layers." + std::to_string(i) + ".codebook.", "embed_sum"));
    }
    // [frames][16]. ears, heard: for checks, the rows before the transformer and before the code books.
    std::vector<int> run(const Rows& sound, Rows* ears = nullptr, Rows* heard = nullptr) const {
        if (sound.empty()) throw std::runtime_error("the recording is empty"); auto x = conv(in_, sound, 7, 1); for (size_t i = 0; i < a_.size(); i++) { auto y = x; elu(y); y = conv(a_[i], y, 3, 1); elu(y); plus(x, b_[i].run(th_, y)); elu(x); x = conv(down_[i], x, size_t(STRIDE[i]) * 2, size_t(STRIDE[i])); } elu(x); x = conv(out_, x, 3, 1); if (ears) *ears = x;
        const size_t n = x.size() / 512; Rows y(x.size()); for (auto& l : layers_) { Narrow past; th_.run(n, [&](size_t t) { normal(&x[t * 512], l.n1, l.b1, &y[t * 512], 1e-5f); }); auto o = l.o.run(th_, past.run(th_, l.q.run(th_, y), l.k.run(th_, y), l.v.run(th_, y), 0, 8, 250)); for (size_t t = 0; t < n; t++) moss::cpu::add_times(&x[t * 512], &o[t * 512], l.s1.data(), 512);
            th_.run(n, [&](size_t t) { normal(&x[t * 512], l.n2, l.b2, &y[t * 512], 1e-5f); }); o = l.up.run(th_, y); gelu(o); o = l.down.run(th_, o); for (size_t t = 0; t < n; t++) moss::cpu::add_times(&x[t * 512], &o[t * 512], l.s2.data(), 512); }
        x = conv(half_, x, 4, 2, true); if (heard) *heard = x; const size_t m = std::min(x.size() / 512, (sound.size() + HOP - 1) / HOP); std::vector<int> codes(m * BOOKS); const auto a = to_[0].run(th_, x), b = to_[1].run(th_, x);
        th_.run(m, [&](size_t t) { Rows r(&a[t * 256], &a[t * 256] + 256); for (int i = 0; i < BOOKS; i++) { if (i == 1) r.assign(&b[t * 256], &b[t * 256] + 256); int best = 0; float least = 1e30f; const auto& e = books_[i]; for (int c = 0; c < CODE; c++) { float d = 0; const float* v = &e[size_t(c) * 256]; { 
#pragma clang fp reassociate(on) contract(fast)
            for (int k = 0; k < 256; k++) d += (r[k] - v[k]) * (r[k] - v[k]); } if (d < least) { least = d; best = c; } } codes[t * BOOKS + i] = best; for (int k = 0; k < 256; k++) r[k] -= e[size_t(best) * 256 + k]; } });
        return codes;
    }
private:
    static constexpr int STRIDE[4] = {4, 5, 6, 8};
    static void elu(Rows& x) { for (auto& v : x) if (v < 0) v = std::expm1(v); }
    // Looks back only. The end is filled up so that every value is used; with `edge` the ends repeat the outermost row instead of being silent.
    Rows conv(const Linear& w, const Rows& x, size_t K, size_t S, bool edge = false) const { const size_t C = w.in, n = x.size() / C, out = (n + S - 1) / S, pad = K - S; Rows y((pad + out * S) * C, 0.0f); std::copy(x.begin(), x.end(), y.begin() + ptrdiff_t(pad * C)); if (edge) { for (size_t t = 0; t < pad; t++) std::copy_n(x.begin(), C, y.begin() + ptrdiff_t(t * C)); for (size_t t = pad + n; t < pad + out * S; t++) std::copy_n(x.end() - ptrdiff_t(C), C, y.begin() + ptrdiff_t(t * C)); } return w.run(th_, y.data(), out, S * C); }
    Threads& th_; Linear in_, out_, half_, to_[2]; std::vector<Linear> a_, b_, down_; std::vector<Layer> layers_; std::vector<Rows> books_;
};

// The loudness of 128 bands of pitch, 93.75 times a second, as a logarithm: [n][128].
inline Rows bands(Threads& th, const Rows& sound) {
    constexpr int N = 1024, STEP = 256, B = 128, PAD = (N - STEP) / 2; if (sound.size() <= PAD) throw std::runtime_error("the recording is too short"); const size_t L = sound.size(), n = (L + 2 * PAD - N) / STEP + 1;
    static const Rows bank = [] { Rows m(size_t(B) * (N / 2 + 1), 0.0f); auto mel = [](double f) { return f < 1000 ? f * 3 / 200 : 15 + std::log(f / 1000) * 27 / std::log(6.4); }; auto hz = [](double v) { return v < 15 ? v * 200 / 3 : 1000 * std::exp((v - 15) * std::log(6.4) / 27); }; const double top = mel(12000); std::vector<double> e(B + 2); for (int i = 0; i < B + 2; i++) e[i] = hz(top * i / (B + 1));
        for (int b = 0; b < B; b++) for (int k = 0; k <= N / 2; k++) { const double f = double(k) * RATE / N, v = std::min((f - e[b]) / (e[b + 1] - e[b]), (e[b + 2] - f) / (e[b + 2] - e[b + 1])); if (v > 0) m[size_t(b) * (N / 2 + 1) + k] = float(v * 2 / (e[b + 2] - e[b])); } return m; }();
    auto value = [&](ptrdiff_t i) { i -= PAD; if (i < 0) i = -i; if (i >= ptrdiff_t(L)) i = 2 * ptrdiff_t(L) - 2 - i; return sound[size_t(i)]; }; Rows o(n * B);
    th.run(n, [&](size_t t) { std::complex<double> x[N]; constexpr double PI = 3.14159265358979323846; for (int i = 0, j = 0; i < N; i++) { x[j] = value(ptrdiff_t(t * STEP) + i) * (0.5 - 0.5 * std::cos(2 * PI * i / N)); int bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit; }
        for (int len = 2; len <= N; len *= 2) for (int k = 0; k < len / 2; k++) { const auto w = std::polar(1.0, -2 * PI * k / len); for (int i = k; i < N; i += len) { const auto a = x[i], b = x[i + len / 2] * w; x[i] = a + b; x[i + len / 2] = a - b; } }
        double a[N / 2 + 1]; for (int k = 0; k <= N / 2; k++) a[k] = std::sqrt(std::norm(x[k]) + 1e-9); for (int b = 0; b < B; b++) { double s = 0; for (int k = 0; k <= N / 2; k++) s += a[k] * bank[size_t(b) * (N / 2 + 1) + k]; o[t * B + b] = float(std::log(std::max(s, 1e-5))); } });
    return o;
}
// Who speaks: ECAPA-TDNN (Desplanques and others, 2020), as large as Qwen3-TTS uses it. Gives one row as wide as the talker.
class Ear {
    struct Block { Linear a, b, c, d; std::vector<Linear> r; };
public:
    Ear(const SafeTensors& f, Threads& th, size_t width) : th_(th) { const std::string s = "speaker_encoder."; auto c = [&](const std::string& n, size_t N, size_t C, size_t K) { return places(f, s + n + ".conv", N, C, K); }; auto l = [&](const std::string& n, size_t N, size_t C) { return places(f, s + n, N, C, 1); }; in_ = c("blocks.0", 512, 128, 5);
        for (int i = 1; i < 4; i++) { const std::string p = "blocks." + std::to_string(i) + "."; Block b{c(p + "tdnn1", 512, 512, 1), c(p + "tdnn2", 512, 512, 1), l(p + "se_block.conv1", 128, 512), l(p + "se_block.conv2", 512, 128), {}}; for (int k = 0; k < 7; k++) b.r.push_back(c(p + "res2net_block.blocks." + std::to_string(k), 64, 64, 3)); blocks_.push_back(std::move(b)); }
        all_ = c("mfa", 1536, 1536, 1); look_ = c("asp.tdnn", 128, 4608, 1); weigh_ = l("asp.conv", 1536, 128); out_ = l("fc", width, 3072); }
    Rows run(const Rows& mel) const {
        const size_t n = mel.size() / 128; if (n < 10) throw std::runtime_error("the recording is too short"); auto x = relu(near(in_, mel, 5, 1)); Rows kept(n * 1536);
        for (size_t i = 0; i < 3; i++) { auto& b = blocks_[i]; auto y = relu(b.a.run(th_, x)); Rows last; for (size_t k = 1; k < 8; k++) { Rows p(n * 64); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < 64; c++) p[t * 64 + c] = y[t * 512 + k * 64 + c] + (k > 1 ? last[t * 64 + c] : 0.0f); last = relu(near(b.r[k - 1], p, 3, i + 2)); for (size_t t = 0; t < n; t++) std::copy_n(&last[t * 64], 64, &y[t * 512 + k * 64]); }
            y = relu(b.b.run(th_, y)); Rows m(512, 0.0f); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < 512; c++) m[c] += y[t * 512 + c] / float(n); m = b.d.run(th_, relu(b.c.run(th_, m))); for (auto& v : m) v = 1 / (1 + std::exp(-v)); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < 512; c++) kept[t * 1536 + i * 512 + c] = x[t * 512 + c] += y[t * 512 + c] * m[c]; }
        x = relu(all_.run(th_, kept)); constexpr size_t C = 1536; Rows w(n * C, 1.0f / float(n)); auto s = stats(x, w), z = Rows(n * 3 * C); for (size_t t = 0; t < n; t++) { std::copy_n(&x[t * C], C, &z[t * 3 * C]); std::copy(s.begin(), s.end(), z.begin() + ptrdiff_t((t * 3 + 1) * C)); }
        w = relu(look_.run(th_, z)); for (auto& v : w) v = std::tanh(v); w = weigh_.run(th_, w); for (size_t c = 0; c < C; c++) { float top = -1e30f; for (size_t t = 0; t < n; t++) top = std::max(top, w[t * C + c]); double sum = 0; for (size_t t = 0; t < n; t++) sum += w[t * C + c] = std::exp(w[t * C + c] - top); for (size_t t = 0; t < n; t++) w[t * C + c] = float(w[t * C + c] / sum); } return out_.run(th_, stats(x, w));
    }
private:
    static Rows relu(Rows x) { for (auto& v : x) v = std::max(v, 0.0f); return x; }
    static Rows stats(const Rows& x, const Rows& w) { constexpr size_t C = 1536; const size_t n = x.size() / C; std::vector<double> m(C, 0.0), d(C, 0.0); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < C; c++) m[c] += double(w[t * C + c]) * x[t * C + c]; for (size_t t = 0; t < n; t++) for (size_t c = 0; c < C; c++) { const double e = x[t * C + c] - m[c]; d[c] += w[t * C + c] * e * e; } Rows o(2 * C); for (size_t c = 0; c < C; c++) { o[c] = float(m[c]); o[C + c] = float(std::sqrt(std::max(d[c], 1e-12))); } return o; }
    // A convolution that looks both ways; beyond the ends the sound is mirrored.
    Rows near(const Linear& w, const Rows& x, size_t K, size_t apart) const { const size_t C = w.in, n = x.size() / C; Rows y(n * K * C); for (size_t t = 0; t < n; t++) for (size_t k = 0; k < K; k++) { ptrdiff_t i = ptrdiff_t(t) + (ptrdiff_t(k) - ptrdiff_t(K / 2)) * ptrdiff_t(apart); if (i < 0) i = -i; if (i >= ptrdiff_t(n)) i = 2 * ptrdiff_t(n) - 2 - i; std::copy_n(&x[size_t(i) * C], C, &y[(t * K + k) * C]); } return w.run(th_, y); }
    Threads& th_; Linear in_, all_, look_, weigh_, out_; std::vector<Block> blocks_;
};

// What the talker is given to read: words through their projection, and codes. D: the talker's width.
class Tables {
public:
    Tables(const SafeTensors& f, Threads& th, size_t width) : D(width), f_(f), th_(th), a_(linear(f, "talker.text_projection.linear_fc1", WORDS, WORDS)), b_(linear(f, "talker.text_projection.linear_fc2", width, WORDS)) {
        const auto& t = f.at("talker.model.text_embedding.weight"); if (t.type != "BF16" || t.dims.size() != 2 || t.dims[1] != WORDS) throw std::runtime_error(f.path + " is not a Qwen3-TTS model"); first = checked(f, "talker.model.codec_embedding.weight", 3072 * D); for (int i = 0; i < BOOKS - 1; i++) { const auto v = checked(f, "talker.code_predictor.model.codec_embedding." + std::to_string(i) + ".weight", CODE * D); rest.insert(rest.end(), v.begin(), v.end()); } }
    Rows words(const std::vector<int>& ids) const { const auto& t = f_.at("talker.model.text_embedding.weight"); Rows x(ids.size() * WORDS); std::vector<uint16_t> h(WORDS); for (size_t i = 0; i < ids.size(); i++) { if (ids[i] < 0 || uint64_t(ids[i]) >= t.dims[0]) throw std::runtime_error("a token beyond the vocabulary"); f_.read(t, h.data(), uint64_t(ids[i]) * WORDS * 2, WORDS * 2); for (int k = 0; k < WORDS; k++) { const uint32_t u = uint32_t(h[k]) << 16; std::memcpy(&x[i * WORDS + k], &u, 4); } }
        x = a_.run(th_, x); moss::cpu::silu(x.data(), x.size()); return b_.run(th_, x); }
    const float* code(int c) const { if (c < 0 || c >= 3072) throw std::runtime_error("a code beyond 3071"); return &first[size_t(c) * D]; }
    const float* fine(int book, int c) const { if (c < 0 || c >= CODE) throw std::runtime_error("a code beyond 2047"); return &rest[(size_t(book - 1) * CODE + size_t(c)) * D]; }  // book: 1 to 15
    void frame(const int* codes, float* to) const { std::copy_n(code(codes[0]), D, to); for (int i = 1; i < BOOKS; i++) { const float* e = fine(i, codes[i]); for (size_t k = 0; k < D; k++) to[k] += e[k]; } }
    const size_t D; Rows first, rest;
private:
    const SafeTensors& f_; Threads& th_; Linear a_, b_;
};
} // namespace b4a::tts
