// The small networks around LTX-2.5's transformer, on the processor: from sound rows to stereo sound at 48,000 values per second, from a picture to its latent
// frame, and from a latent video to one of twice the width and height. They run once per video and are small beside the transformer, so they leave the card alone.
// The networks follow Hugging Face diffusers (Apache-2.0: autoencoder_kl_ltx2_audio.py, vocoder.py, autoencoder_kl_ltx2.py, latent_upscaler_ltx2.py); the code is our own.
#pragma once
#include <functional>
#include "cpu_moss.hpp"

namespace b4a::video::cpu {
using namespace b4a::moss::cpu;
constexpr double PI = 3.14159265358979323846;
inline size_t up16(size_t n) { return (n + 15) / 16 * 16; }
// Points in time, height and width, each with c floats (a multiple of 16) in a row.
struct Grid { Block<float> p; size_t c = 0, t = 0, h = 0, w = 0; Grid() = default; Grid(size_t C, size_t T, size_t H, size_t W) : p(C * T * H * W), c(C), t(T), h(H), w(W) {} float* at(size_t T, size_t H, size_t W) const { return p + ((T * h + H) * w + W) * c; } size_t points() const { return t * h * w; } };
// places: the kernel in time, height and width. before: how many of them lie before the point.
struct Conv { Floats w; std::vector<float> b; size_t in = 0, out = 0, kt = 1, kh = 1, kw = 1, bt = 0, bh = 0, bw = 0; };

#pragma clang attribute push(__attribute__((target("avx2,fma,f16c"))), apply_to = function)
// y = x + sin(pi m x)^2 s for one point of c channels
inline void snake(const float* x, const float* m, const float* s, float* y, size_t c) {
    auto k = [](float v) { return _mm256_set1_ps(v); };
    for (size_t i = 0; i < c; i += 8) { const __m256 v = _mm256_loadu_ps(x + i); __m256 a = _mm256_mul_ps(v, _mm256_loadu_ps(m + i)); a = _mm256_sub_ps(a, _mm256_round_ps(a, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC)); const __m256 z = _mm256_mul_ps(a, a);
        __m256 p = _mm256_fmadd_ps(z, k(-0.0073704309457144f), k(0.0821458866111282f)); p = _mm256_fmadd_ps(p, z, k(-0.599264529320792f)); p = _mm256_fmadd_ps(p, z, k(2.550164039877345f)); p = _mm256_fmadd_ps(p, z, k(-5.16771278004997f)); p = _mm256_fmadd_ps(p, z, k(3.141592653589793f));
        p = _mm256_mul_ps(p, a); _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_mul_ps(p, p), _mm256_loadu_ps(s + i), v)); }
}
inline void add_scaled(float* y, const float* x, float f, size_t n) { const __m256 k = _mm256_set1_ps(f); for (size_t i = 0; i < n; i += 8) _mm256_storeu_ps(y + i, _mm256_fmadd_ps(_mm256_loadu_ps(x + i), k, _mm256_loadu_ps(y + i))); }
#pragma clang attribute pop

class Net {
protected:
    Net(Threads& t, const std::string& path) : t_(t), f_(path) { if (b4a::cpu::isa() == b4a::cpu::Isa::None) throw std::runtime_error("this CPU has no AVX2 and FMA, which video needs"); }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    static Conv make(const std::vector<float>& w, std::vector<float> b, size_t O, size_t I, size_t kt, size_t kh, size_t kw) {  // w: [O][I][places]
        const size_t P = kt * kh * kw, N = up16(O), C = up16(I); std::vector<float> m(N * P * C, 0.0f); for (size_t o = 0; o < O; o++) for (size_t i = 0; i < I; i++) for (size_t s = 0; s < P; s++) m[(o * P + s) * C + i] = w[(o * I + i) * P + s];
        Conv c; c.w = pack_floats(m.data(), N, P * C); b.resize(N, 0.0f); c.b = std::move(b); c.in = C; c.out = N; c.kt = kt; c.kh = kh; c.kw = kw; c.bt = kt / 2; c.bh = kh / 2; c.bw = kw / 2; return c; }
    std::vector<float> bias(const std::string& n) const { return f_.find(n + ".bias") ? f_.floats(n + ".bias") : std::vector<float>(); }
    // Zeros beyond the edges. add: onto y. apart: distance of the places along the width.
    void convolve(const Conv& f, const Grid& x, Grid& y, size_t apart = 1, bool add = false) const {
        if (x.c != f.in || y.c != f.out || x.t != y.t || x.h != y.h || x.w != y.w) throw std::runtime_error("a convolution does not fit"); constexpr size_t T = 24; const size_t K = f.w.K, C = x.c, parts = (x.w + T - 1) / T;
        t_.run(x.t * x.h * parts, [&](size_t j) { const size_t a = j % parts * T, h = j / parts % x.h, t = j / parts / x.h, n = std::min(T, x.w - a); const float* from = x.at(t, h, a); static thread_local std::vector<float> in;
            if (K != C) { in.assign(T * K, 0.0f); for (size_t pt = 0; pt < f.kt; pt++) for (size_t ph = 0; ph < f.kh; ph++) { const long tt = long(t + pt) - long(f.bt), hh = long(h + ph) - long(f.bh); if (tt < 0 || hh < 0 || tt >= long(x.t) || hh >= long(x.h)) continue;
                for (size_t pw = 0; pw < f.kw; pw++) for (size_t i = 0; i < n; i++) { const long ww = long(a + i) + (long(pw) - long(f.bw)) * long(apart); if (ww >= 0 && ww < long(x.w)) std::memcpy(&in[i * K + ((pt * f.kh + ph) * f.kw + pw) * C], x.at(size_t(tt), size_t(hh), size_t(ww)), C * 4); } } from = in.data(); }
            float* to = y.at(t, h, a); multiply(n, K, from, K, f.w.w.data(), f.out, to, f.out, add); for (size_t i = 0; i < n; i++) for (size_t c = 0; c < f.out; c++) to[i * f.out + c] += f.b[c]; });
    }
    Grid convolve(const Conv& f, const Grid& x, size_t apart = 1) const { Grid y(f.out, x.t, x.h, x.w); convolve(f, x, y, apart); return y; }
    // y = silu(x / rms over the channels)
    Grid unit_curve(const Grid& x, float eps) const { Grid y(x.c, x.t, x.h, x.w); const std::vector<float> one(x.c, 1.0f), none(x.c, 0.0f); t_.run(x.t * x.h, [&](size_t r) { for (size_t k = 0; k < x.w; k++) unit(x.p + (r * x.w + k) * x.c, one.data(), none.data(), y.p + (r * x.w + k) * x.c, x.c, eps); silu(y.p + r * x.w * x.c, x.w * x.c); }); return y; }
    Threads& t_; SafeTensors f_;
};

class SoundDecoder : public Net {
    struct Res { Conv a, b, skip; bool skips = false; }; struct Curve { std::vector<float> turns, share, up, down; }; struct Amp { Curve a[3], b[3]; Conv ca[3], cb[3]; };
    struct Up { std::vector<float> w; Floats part[8]; std::vector<float> b; size_t in = 0, out = 0, k = 0, s = 0; }; struct Voice { Conv in, out; std::vector<Up> ups; std::vector<Amp> amps; Curve end; };
public:
    SoundDecoder(Threads& t, const std::string& path) : Net(t, path) {
        if (!f_.find("audio_vae.decoder.conv_in.conv.weight") || !f_.find("vocoder.bwe_generator.conv_pre.weight")) throw std::runtime_error(path + " is not LTX-2.5's sound decoder");
        mean_ = vec("audio_vae.per_channel_statistics.mean-of-means", 128); dev_ = vec("audio_vae.per_channel_statistics.std-of-means", 128); const std::string d = "audio_vae.decoder.";
        in_ = flat(d + "conv_in"); mid_[0] = res(d + "mid.block_1"); mid_[1] = res(d + "mid.block_2"); for (int l = 0; l < 3; l++) { const std::string u = d + "up." + std::to_string(l) + "."; for (int i = 0; i < 3; i++) up_[l][i] = res(u + "block." + std::to_string(i)); if (l) grow_[l] = flat(u + "upsample.conv"); } out_ = flat(d + "conv_out");
        low_ = voice("vocoder.vocoder.", {5, 2, 2, 2, 2, 2}); high_ = voice("vocoder.bwe_generator.", {6, 5, 2, 2, 2}); mel_ = vec("vocoder.mel_stft.mel_basis", 64 * 257); waves_ = vec("vocoder.mel_stft.stft_fn.forward_basis", 514 * 512);
    }
    // rows: [n][128] as the transformer makes them. Gives [(4 n - 3) * 480][2], 48,000 per second.
    std::vector<float> decode(const float* rows, size_t n) const {
        if (n < 2) throw std::runtime_error("no sound to decode"); const Grid m = tones(rows, n); const size_t F = m.h; Grid in(128, 1, 1, F); for (size_t t = 0; t < F; t++) for (size_t k = 0; k < 64; k++) for (size_t c = 0; c < 2; c++) in.at(0, 0, t)[c * 64 + k] = m.at(0, t, k)[c];
        const std::vector<float> x = speak(low_, std::move(in)); const size_t N = x.size() / 2, M = (N + 79) / 80;  // 16,000 per second; now the tones above it are made up from what is there
        Grid t2(128, 1, 1, M); t_.run(M, [&](size_t f) { for (size_t c = 0; c < 2; c++) { alignas(32) float piece[512], size[264] = {}; for (long i = 0; i < 512; i++) { const long at = long(f) * 80 + i - 432; piece[i] = at >= 0 && at < long(N) ? x[size_t(at) * 2 + c] : 0.0f; }
            for (size_t k = 0; k < 257; k++) { const float a = dot(&waves_[k * 512], piece, 512), b = dot(&waves_[(257 + k) * 512], piece, 512); size[k] = std::sqrt(a * a + b * b); } for (size_t k = 0; k < 64; k++) { float s = 0; for (size_t i = 0; i < 257; i++) s += mel_[k * 257 + i] * size[i]; t2.at(0, 0, f)[c * 64 + k] = std::log(std::max(s, 1e-5f)); } } });
        std::vector<float> y = speak(high_, std::move(t2)); y.resize(N * 3 * 2);
        float hann[43]; for (int i = 0; i < 43; i++) { const double at = (i / 3.0 - 7) * 0.99, c = std::clamp(at, -6.0, 6.0), w = std::cos(c * PI / 12); hann[i] = float((at == 0 ? 1.0 : std::sin(PI * at) / (PI * at)) * w * w * 0.99); }  // the ratio 3 already multiplied in
        t_.run((N * 3 + 4095) / 4096, [&](size_t j) { for (size_t i = j * 4096; i < std::min(N * 3, (j + 1) * 4096); i++) for (size_t c = 0; c < 2; c++) { const long p = long(i) + 42; float s = 0; for (long k = p % 3; k < 43; k += 3) { const long at = std::clamp((p - k) / 3 - 7, 0L, long(N) - 1); s += hann[k] * x[size_t(at) * 2 + c]; } float& v = y[i * 2 + c]; v = std::clamp(v + s, -1.0f, 1.0f); if (!std::isfinite(v)) v = 0.0f; } });
        return y;
    }
private:
    Conv flat(const std::string& n) const { const auto& d = f_.at(n + ".conv.weight").dims; Conv c = make(f_.floats(n + ".conv.weight"), bias(n + ".conv"), d[0], d[1], 1, d[2], d[3]); c.bh = d[2] - 1; return c; }  // height is time: it sees only what came before
    Res res(const std::string& n) const { Res r; r.a = flat(n + ".conv1"); r.b = flat(n + ".conv2"); r.skips = f_.find(n + ".nin_shortcut.conv.weight") != nullptr; if (r.skips) r.skip = flat(n + ".nin_shortcut"); return r; }
    Grid block(const Res& r, Grid x) const { Grid h = convolve(r.a, unit_curve(x, 1e-6f)); h = unit_curve(h, 1e-6f); if (r.skips) x = convolve(r.skip, x); convolve(r.b, h, x, 1, true); return x; }
    Grid tones(const float* rows, size_t n) const {  // [4 n - 3 moments][64 tones][2], the logarithm of how loud each is
        Grid z(16, 1, n, 16); std::memset(z.p.p, 0, z.p.n * 4); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < 8; c++) for (size_t m = 0; m < 16; m++) z.at(0, t, m)[c] = rows[t * 128 + c * 16 + m] * dev_[c * 16 + m] + mean_[c * 16 + m];
        Grid x = convolve(in_, z); for (auto& r : mid_) x = block(r, std::move(x));
        for (int l = 2; l >= 0; l--) { for (auto& r : up_[l]) x = block(r, std::move(x)); if (l) { Grid b(x.c, 1, x.h * 2, x.w * 2); t_.run(b.h, [&](size_t y) { for (size_t k = 0; k < b.w; k++) std::memcpy(b.at(0, y, k), x.at(0, y / 2, k / 2), x.c * 4); }); b = convolve(grow_[l], b); x = Grid(b.c, 1, b.h - 1, b.w); std::memcpy(x.p.p, b.at(0, 1, 0), x.points() * x.c * 4); } }
        return convolve(out_, unit_curve(x, 1e-6f));
    }
    Conv line(const std::string& n) const { const auto& d = f_.at(n + ".weight").dims; return make(f_.floats(n + ".weight"), bias(n), d[0], d[1], 1, 1, d[2]); }
    Curve curve(const std::string& n) const { Curve c; auto a = f_.floats(n + ".act.alpha"), b = f_.floats(n + ".act.beta"); for (auto& v : a) v = float(std::exp(double(v)) / PI); for (auto& v : b) v = float(1 / (std::exp(double(v)) + 1e-9)); a.resize(up16(a.size()), 0.0f); b.resize(up16(b.size()), 0.0f); c.turns = a; c.share = b; c.up = vec(n + ".upsample.filter", 12); c.down = vec(n + ".downsample.lowpass.filter", 12); return c; }
    Voice voice(const std::string& p, const std::vector<int>& grow) const {
        Voice v; v.in = line(p + "conv_pre"); v.out = line(p + "conv_post"); v.end = curve(p + "act_post"); for (size_t i = 0; i < grow.size(); i++) { const std::string n = p + "ups." + std::to_string(i); const auto& d = f_.at(n + ".weight").dims; Up u; u.s = size_t(grow[i]); u.k = d[2]; const auto w = f_.floats(n + ".weight"); const size_t I = up16(d[0]), O = up16(d[1]), S = u.s; u.in = I; u.out = O; u.b = bias(n); u.b.resize(O, 0.0f);
            for (size_t r = 0; r < S; r++) { const size_t P = (u.k - r + S - 1) / S; std::vector<float> m(O * P * I, 0.0f); for (size_t q = 0; q < P; q++) for (size_t o = 0; o < d[1]; o++) for (size_t c = 0; c < d[0]; c++) m[(o * P + q) * I + c] = w[(c * d[1] + o) * u.k + r + q * S]; u.part[r] = pack_floats(m.data(), O, P * I); }  // place q: q moments earlier
            v.ups.push_back(std::move(u));
            for (int j = 0; j < 3; j++) { const std::string r = p + "resblocks." + std::to_string(i * 3 + size_t(j)) + "."; Amp a; for (int k = 0; k < 3; k++) { const std::string s = std::to_string(k); a.a[k] = curve(r + "acts1." + s); a.b[k] = curve(r + "acts2." + s); a.ca[k] = line(r + "convs1." + s); a.cb[k] = line(r + "convs2." + s); } v.amps.push_back(std::move(a)); } }
        return v;
    }
    // Twice as many moments, the curve, and back: so that the overtones it makes do not fold down into what can be heard.
    void bend(const Curve& f, const Grid& x, Grid& y) const {
        const long N = long(x.w); const size_t C = x.c; constexpr long T = 256; t_.run(size_t((N + T - 1) / T), [&](size_t j) { const long a = long(j) * T, b = std::min(N, a + T), lo = std::max(0L, 2 * a - 5), hi = std::min(2 * N - 1, 2 * (b - 1) + 6); static thread_local std::vector<float> v; v.assign(size_t(hi - lo + 1) * C, 0.0f);
            for (long m = lo; m <= hi; m++) { float* o = &v[size_t(m - lo) * C]; const long p = m + 15; for (long k = p & 1; k < 12; k += 2) add_scaled(o, x.at(0, 0, size_t(std::clamp((p - k) / 2 - 5, 0L, N - 1))), 2 * f.up[size_t(k)], C); snake(o, f.turns.data(), f.share.data(), o, C); }
            for (long n = a; n < b; n++) { float* o = y.at(0, 0, size_t(n)); std::memset(o, 0, C * 4); for (long k = 0; k < 12; k++) add_scaled(o, &v[size_t(std::clamp(2 * n + k - 5, 0L, 2 * N - 1) - lo) * C], f.down[size_t(k)], C); } });
    }
    std::vector<float> speak(const Voice& v, Grid x) const {
        x = convolve(v.in, x);
        for (size_t i = 0; i < v.ups.size(); i++) { const Up& u = v.ups[i]; const size_t S = u.s, P = (u.k - S) / 2, n = x.w * S; Grid y(u.out, 1, 1, n);
            t_.run((n + 255) / 256, [&](size_t j) { static thread_local std::vector<float> in; for (size_t t = j * 256; t < std::min(n, (j + 1) * 256); t++) { const size_t p = t + P, r = p % S; const Floats& w = u.part[r]; in.assign(w.K, 0.0f); for (size_t q = 0; q * u.in < w.K; q++) { const long at = long(p / S) - long(q); if (at >= 0 && at < long(x.w)) std::memcpy(&in[q * u.in], x.at(0, 0, size_t(at)), u.in * 4); }
                float* o = y.at(0, 0, t); multiply(1, w.K, in.data(), w.K, w.w.data(), u.out, o, u.out, false); for (size_t c = 0; c < u.out; c++) o[c] += u.b[c]; } });
            Grid sum(y.c, 1, 1, n), a(y.c, 1, 1, n), b(y.c, 1, 1, n), h(y.c, 1, 1, n); std::memset(sum.p.p, 0, sum.p.n * 4); static const size_t apart[3] = {1, 3, 5};
            for (size_t j = 0; j < 3; j++) { const Amp& r = v.amps[i * 3 + j]; std::memcpy(h.p.p, y.p.p, h.p.n * 4); for (size_t k = 0; k < 3; k++) { bend(r.a[k], h, a); convolve(r.ca[k], a, b, apart[k]); bend(r.b[k], b, a); convolve(r.cb[k], a, h, 1, true); } t_.run((n + 255) / 256, [&](size_t q) { const size_t s = q * 256; add_scaled(sum.at(0, 0, s), h.at(0, 0, s), 1.0f / 3, std::min<size_t>(256, n - s) * h.c); }); }
            x = std::move(sum); }
        Grid e(x.c, 1, 1, x.w); bend(v.end, x, e); const Grid o = convolve(v.out, e); std::vector<float> s(o.w * 2); for (size_t t = 0; t < o.w; t++) for (size_t c = 0; c < 2; c++) s[t * 2 + c] = o.at(0, 0, t)[c]; return s;
    }
    std::vector<float> mean_, dev_, mel_, waves_; Conv in_, out_, grow_[3]; Res mid_[2], up_[3][3]; Voice low_, high_;
};

// One picture to one latent frame. The network is made for videos and its convolutions look back in time; a single frame then sees itself again and again, so their weights are added up over time.
class PictureEncoder : public Net {
public:
    PictureEncoder(Threads& t, const std::string& path) : Net(t, path) {
        if (!f_.find("encoder.conv_in.conv.weight")) throw std::runtime_error(path + " has no picture encoder"); mean_ = vec("per_channel_statistics.mean-of-means", 128); dev_ = vec("per_channel_statistics.std-of-means", 128);
        in_ = conv("encoder.conv_in"); for (int i = 0; i < 9; i++) { const std::string p = "encoder.down_blocks." + std::to_string(i) + "."; if (i % 2) half_[i / 2] = conv(p + "conv"); else for (int k = 0; f_.find(p + "res_blocks." + std::to_string(k) + ".conv1.conv.weight"); k++) { const std::string r = p + "res_blocks." + std::to_string(k) + "."; res_[i / 2].push_back({conv(r + "conv1"), conv(r + "conv2")}); } } out_ = conv("encoder.conv_out");
    }
    // rgb: [32 h][32 w][3], -1 .. 1. Gives [h][w][128], normalized as the transformer wants it.
    std::vector<float> encode(const float* rgb, size_t h, size_t w) const {
        Grid x(48, 1, h * 8, w * 8); t_.run(x.h, [&](size_t y) { for (size_t k = 0; k < x.w; k++) { float* o = x.at(0, y, k); for (size_t c = 0; c < 3; c++) for (size_t a = 0; a < 4; a++) for (size_t b = 0; b < 4; b++) o[(c * 4 + a) * 4 + b] = rgb[((y * 4 + b) * w * 32 + k * 4 + a) * 3 + c]; } });
        x = convolve(in_, x); static const size_t steps[4][2] = {{1, 2}, {2, 1}, {2, 2}, {2, 2}}, many[4] = {256, 512, 1024, 1024};  // in time, in height and width
        for (int l = 0; l < 5; l++) { for (auto& [a, b] : res_[l]) { Grid y = convolve(a, unit_curve(x, 1e-8f)); convolve(b, unit_curve(y, 1e-8f), x, 1, true); } if (l < 4) x = halved(half_[l], x, steps[l][0], steps[l][1], many[l]); }
        const Grid o = convolve(out_, unit_curve(x, 1e-8f)); std::vector<float> z(h * w * 128); for (size_t i = 0; i < h * w; i++) for (size_t c = 0; c < 128; c++) z[i * 128 + c] = (o.p[i * o.c + c] - mean_[c]) / dev_[c]; return z;
    }
    const std::vector<float>& mean() const { return mean_; }
    const std::vector<float>& deviation() const { return dev_; }
private:
    Conv conv(const std::string& n) const { const auto& d = f_.at(n + ".conv.weight").dims; if (d.size() != 5 || d[2] != 3 || d[3] != 3) throw std::runtime_error(n + " has an unexpected size"); const auto w = f_.floats(n + ".conv.weight"); std::vector<float> s(size_t(d[0] * d[1]) * 9, 0.0f); for (size_t i = 0; i < d[0] * d[1]; i++) for (size_t t = 0; t < 3; t++) for (size_t k = 0; k < 9; k++) s[i * 9 + k] += w[(i * 3 + t) * 9 + k]; return make(s, bias(n + ".conv"), d[0], d[1], 1, 3, 3); }
    // Neighbours in time and space become channels; what was there before is averaged down to as many and added.
    Grid halved(const Conv& f, const Grid& x, size_t T, size_t S, size_t C) const {
        const Grid a = convolve(f, x); const size_t P = T * S * S, group = x.c * P / C, c0 = C / P; Grid y(C, 1, x.h / S, x.w / S); t_.run(y.h, [&](size_t r) { std::vector<float> all(x.c * P); for (size_t k = 0; k < y.w; k++) { float* o = y.at(0, r, k);
            for (size_t p = 0; p < P; p++) { const size_t s = p % (S * S); const float *u = a.at(0, r * S + s / S, k * S + s % S), *v = x.at(0, r * S + s / S, k * S + s % S); for (size_t c = 0; c < c0; c++) o[c * P + p] = u[c]; for (size_t c = 0; c < x.c; c++) all[c * P + p] = v[c]; }
            for (size_t c = 0; c < C; c++) { float s = 0; for (size_t g = 0; g < group; g++) s += all[c * group + g]; o[c] += s / float(group); } } }); return y;
    }
    std::vector<float> mean_, dev_; Conv in_, out_, half_[4]; std::vector<std::pair<Conv, Conv>> res_[5];
};

// Latent videos of twice the width and height.
class Upscaler : public Net {
    struct Norm { std::vector<float> w, b; }; struct Res { Conv a, b; Norm na, nb; };
public:
    Upscaler(Threads& t, const std::string& path) : Net(t, path) {
        if (!f_.find("initial_conv.weight") || !f_.find("upsampler.0.weight")) throw std::runtime_error(path + " is not LTX-2.5's latent upscaler"); in_ = conv("initial_conv"); on_ = norm("initial_norm"); grow_ = conv("upsampler.0"); out_ = conv("final_conv");
        for (int i = 0; i < 4; i++) { a_[i] = res("res_blocks." + std::to_string(i)); b_[i] = res("post_upsample_res_blocks." + std::to_string(i)); }
    }
    // latent: [t][h][w][128], not normalized. Gives [t][2 h][2 w][128]. step may stop the work by returning false.
    std::vector<float> grow(const float* z, size_t t, size_t h, size_t w, const std::function<bool(int, int)>& step = {}) const {
        Grid x(128, t, h, w); std::memcpy(x.p.p, z, x.points() * 512); x = convolve(in_, x); level(on_, x); silu(x); int done = 0; for (auto& r : a_) { block(r, x); if (step && !step(++done, 9)) return {}; }
        { const Grid many = convolve(grow_, x); const size_t C = x.c; Grid big(C, t, h * 2, w * 2); t_.run(t * h * 2, [&](size_t j) { const size_t y = j % (h * 2), f = j / (h * 2); for (size_t k = 0; k < w * 2; k++) { const float* m = many.at(f, y / 2, k / 2) + y % 2 * 2 + k % 2; float* o = big.at(f, y, k); for (size_t c = 0; c < C; c++) o[c] = m[c * 4]; } }); x = std::move(big); }
        for (auto& r : b_) { block(r, x); if (step && !step(++done, 9)) return {}; } const Grid o = convolve(out_, x); return std::vector<float>(o.p.p, o.p.p + o.points() * 128);
    }
private:
    Conv conv(const std::string& n) const { const auto& d = f_.at(n + ".weight").dims; const bool deep = d.size() == 5; return make(f_.floats(n + ".weight"), bias(n), d[0], d[1], deep ? d[2] : 1, d[deep ? 3 : 2], d[deep ? 4 : 3]); }
    Norm norm(const std::string& n) const { return {vec(n + ".weight", 1024), vec(n + ".bias", 1024)}; }
    Res res(const std::string& n) const { return {conv(n + ".conv1"), conv(n + ".conv2"), norm(n + ".norm1"), norm(n + ".norm2")}; }
    void silu(Grid& x) const { t_.run(x.t * x.h, [&](size_t r) { moss::cpu::silu(x.at(0, 0, 0) + r * x.w * x.c, x.w * x.c); }); }
    void level(const Norm& n, Grid& x) const {  // 32 groups of channels to mean 0 and variance 1 over the whole video
        const size_t R = x.t * x.h, G = x.c / 32; std::vector<double> s(R * 64, 0.0); t_.run(R, [&](size_t r) { std::vector<float> a(x.c, 0.0f), q(x.c, 0.0f); for (size_t k = 0; k < x.w; k++) { const float* p = x.p + (r * x.w + k) * x.c; for (size_t c = 0; c < x.c; c++) { a[c] += p[c]; q[c] += p[c] * p[c]; } } for (size_t c = 0; c < x.c; c++) { s[r * 64 + c / G] += a[c]; s[r * 64 + 32 + c / G] += q[c]; } });
        std::vector<float> mul(x.c), add(x.c); const double count = double(G) * double(x.points()); for (size_t g = 0; g < 32; g++) { double m = 0, v = 0; for (size_t r = 0; r < R; r++) { m += s[r * 64 + g]; v += s[r * 64 + 32 + g]; } m /= count; v = v / count - m * m; const double f = 1 / std::sqrt(std::max(v, 0.0) + 1e-5); for (size_t c = g * G; c < (g + 1) * G; c++) { mul[c] = float(f * n.w[c]); add[c] = float(n.b[c] - m * f * n.w[c]); } }
        t_.run(R, [&](size_t r) { for (size_t k = 0; k < x.w; k++) { float* p = x.p + (r * x.w + k) * x.c; for (size_t c = 0; c < x.c; c++) p[c] = p[c] * mul[c] + add[c]; } });
    }
    void block(const Res& r, Grid& x) const { Grid y = convolve(r.a, x); level(r.na, y); silu(y); y = convolve(r.b, y); level(r.nb, y); t_.run(x.t * x.h, [&](size_t j) { float *a = x.p + j * x.w * x.c, *b = y.p + j * x.w * x.c; for (size_t i = 0; i < x.w * x.c; i++) a[i] += b[i]; }); silu(x); }
    Conv in_, grow_, out_; Norm on_; Res a_[4], b_[4];
};
} // namespace b4a::video::cpu
