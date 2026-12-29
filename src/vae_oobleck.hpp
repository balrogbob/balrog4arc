// The decoder that turns ACE-Step's rows of music into sound (and the encoder for the way back), 48,000 values per second for each of two channels: Stability AI's Oobleck, in fp16 on the XMX units.
// Architecture as in diffusers' AutoencoderOobleck (Apache-2.0); the code is our own. Five times the sound gets 10, 6, 4, 4 and 2 times as long, each time followed by
// three pairs of convolutions, with the curve x + sin(a x)^2 / b between them.
//
// Sounds: [channel / 16][time][16], with 64 zeros before and at least 64 after, so that no convolution has to treat the ends apart. Long songs are decoded in pieces
// that overlap by more than the decoder can see, so the pieces fit exactly.
#pragma once
#include <functional>
#include "carry_ace.hpp"
#include "engine_moss.hpp"

namespace b4a::ace {
using namespace moss;
constexpr int EDGE = 64, RATE = 48000, HOP = 1920;
struct Sound { half* p = nullptr; int c = 0, n = 0; int room() const { return (n + 31) / 32 * 32; } size_t plane() const { return size_t(room() + 2 * EDGE) * 16; } size_t size() const { return plane() * (c / 16); } };
MOSS_FN void store16(half* p, es::simd<float, 16> v) { es::simd<half, 16> o = es::convert<half>(v); es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(p), es::simd<uint32_t, 8>(o.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); }
inline int runs(int blocks, int planes) { return std::max(1, (blocks * planes + 16383) / 16384); }  // blocks per thread, so that no launch has more than about 16,000 threads

inline sycl::event clear_ends(sycl::queue& q, Sound a) {
    const size_t P = a.plane(); half* p = a.p; const int n = a.n, last = a.room() + EDGE;
    return launch<1, 0>(q, size_t(a.c / 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { half* r = p + it.get_global_linear_id() * P + EDGE * 16; es::simd<float, 16> z = 0.0f; for (int t = -EDGE; t < 0; t++) store16(r + t * 16, z); for (int t = n; t < last; t++) store16(r + t * 16, z); });
}
// b = a + sin(alpha a)^2 / beta. The hardware's sine is off by up to 0.0008, too much for sound; so the angle is brought to a quarter turn and a polynomial does the rest.
inline sycl::event snake(sycl::queue& q, Sound a, const float* turns, const float* share, Sound b) {  // turns: alpha / pi, share: 1 / beta
    const int B = a.room() / 32, G = runs(B, a.c / 16), L = (B + G - 1) / G; const size_t P = a.plane(); const half* p = a.p; half* o = b.p;
    return launch<1, 0>(q, size_t(a.c / 16) * L, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), c = id / L; es::simd<float, 16> m1 = loadf<16>(turns + c * 16), s1 = loadf<16>(share + c * 16); es::simd<float, 64> M, S;
#pragma unroll
        for (int i = 0; i < 4; i++) { M.template select<16, 1>(i * 16) = m1; S.template select<16, 1>(i * 16) = s1; }
        const int from = id % L * G * 32, to = from + G * 32 < B * 32 ? from + G * 32 : B * 32;
        for (int t = from; t < to; t += 4) { const size_t at = size_t(c) * P + size_t(t + EDGE) * 16; es::simd<float, 64> x = es::convert<float>(loadh<64>(p + at)), y = x * M; y -= es::rnde<float, 64>(y); es::simd<float, 64> z = y * y, s = z * -0.00737043094571435f + 0.0821458866111282f;
            s = s * z - 0.599264529320792f; s = s * z + 2.550164039877345f; s = s * z - 5.16771278004997f; s = s * z + 3.141592653589793f; s *= y; x += s * s * S; es::simd<half, 64> h = es::convert<half>(x);
            es::block_store<uint32_t, 32>(reinterpret_cast<uint32_t*>(o + at), es::simd<uint32_t, 32>(h.template bit_cast_view<uint32_t>()), es::properties{es::alignment<STORE>}); } });
}
// 32 moments of 16 channels: acc[8 channels][8 moments][moment][channel] += the weights of one place, w[n % 16 / 8], times 16 inputs of each moment.
MOSS_FN void add_place(es::simd<float, 512>& acc, const half* w0, const half* w1, const half* in) {
    es::simd<half, 128> a = loadh<128>(w0), b = loadh<128>(w1);
#pragma unroll
    for (int y = 0; y < 4; y++) { es::simd<half, 128> x = loadh<128>(in + y * 128); acc.template select<64, 1>(y * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(y * 64)), a, x); acc.template select<64, 1>(256 + y * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(256 + y * 64)), b, x); }
}
MOSS_FN es::simd<float, 16> moment(es::simd<float, 512>& acc, int t) { es::simd<float, 16> v; v.template select<8, 1>(0) = acc.template select<8, 1>(t * 8); v.template select<8, 1>(8) = acc.template select<8, 1>(256 + t * 8); return v; }
enum class To { Store, Add, Ears };  // Ears: only the first two channels, as float [time][2]
// A convolution over 7 or 1 places, `apart` moments from each other; `back` of them lie before the moment itself, half of them if nothing is said. w: [n / 8][place][k / 16][pair][n % 8][2].
template <int PLACES, To F> sycl::event convolve(sycl::queue& q, const half* w, const float* bias, Sound a, Sound b, int apart = 1, float* ears = nullptr, int back = PLACES / 2) {
    if (a.n != b.n || back < 0 || back >= PLACES || std::max(back, PLACES - 1 - back) * apart > EDGE) throw std::runtime_error("a convolution of this shape has no kernel");
    const int KB = a.c / 16, B = b.room() / 32, G = runs(B, b.c / 16), L = (B + G - 1) / G, n = b.n; const size_t pa = a.plane(), pb = b.plane(); const half* A = a.p; half* O = b.p;
    return launch<1, 0>(q, size_t(b.c / 16) * L, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), c = id / L, b0 = id % L * G, b1 = b0 + G < B ? b0 + G : B; const half* W = w + size_t(c) * 2 * PLACES * KB * 128; es::simd<float, 16> bi = 0.0f; if (bias) bi = loadf<16>(bias + c * 16);
        for (int block = b0; block < b1; block++) { es::simd<float, 512> acc = 0.0f; const int t0 = block * 32;
            for (int k = 0; k < KB; k++)
#pragma nounroll
                for (int s = 0; s < PLACES; s++) add_place(acc, W + (size_t(s) * KB + k) * 128, W + (size_t(s + PLACES) * KB + k) * 128, A + size_t(k) * pa + size_t(t0 + EDGE + (s - back) * apart) * 16);
#pragma unroll
            for (int t = 0; t < 32; t++) if (t0 + t < n) { es::simd<float, 16> v = moment(acc, t) + bi;
                if constexpr (F == To::Ears) es::block_store<float, 2>(ears + size_t(t0 + t) * 2, es::simd<float, 2>(v.template select<2, 1>(0)), es::properties{es::alignment<4>});
                else { half* to = O + size_t(c) * pb + size_t(t0 + t + EDGE) * 16; if constexpr (F == To::Add) v += es::convert<float>(loadh<16>(to)); store16(to, v); } } } });
}
// The way to a longer sound: moment t of b, counted from `cut` (S / 2) earlier, is made from the moments i = t / S and i - 1 of a, with weights that depend on t % S.
// w: [n / 8][t % S][i or i - 1][k / 16][pair][n % 8][2]
inline sycl::event lengthen(sycl::queue& q, const half* w, const float* bias, Sound a, Sound b, int S, int cut = -1) {
    if (cut < 0 && S % 2 == 0) cut = S / 2; if (b.n != a.n * S || cut < 0 || cut > S) throw std::runtime_error("a sound of this length has no kernel");
    const int KB = a.c / 16, B = a.n / 32 + 1, G = runs(B, b.c / 16 * S), L = (B + G - 1) / G, n = b.n; const size_t pa = a.plane(), pb = b.plane(); const half* A = a.p; half* O = b.p;
    return launch<1, 0>(q, size_t(b.c / 16) * S * L, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), c = id / (S * L), r = id / L % S, b0 = id % L * G, b1 = b0 + G < B ? b0 + G : B; const half *W0 = w + (size_t(c) * 2 * S + r) * 2 * KB * 128, *W1 = W0 + size_t(S) * 2 * KB * 128; es::simd<float, 16> bi = loadf<16>(bias + c * 16);
        for (int block = b0; block < b1; block++) { es::simd<float, 512> acc = 0.0f; const int i0 = block * 32;
            for (int k = 0; k < KB; k++)
#pragma nounroll
                for (int s = 0; s < 2; s++) add_place(acc, W0 + (size_t(s) * KB + k) * 128, W1 + (size_t(s) * KB + k) * 128, A + size_t(k) * pa + size_t(i0 + EDGE - s) * 16);
#pragma unroll
            for (int i = 0; i < 32; i++) { const int t = (i0 + i) * S + r - cut; if (t >= 0 && t < n) store16(O + size_t(c) * pb + size_t(t + EDGE) * 16, moment(acc, i) + bi); } } });
}

// The way to a shorter sound: moment t of b is made from 2 S moments of a, of which the first lies S / 2 before t S. Weights as for convolve, with 2 S places.
inline sycl::event shorten(sycl::queue& q, const half* w, const float* bias, Sound a, Sound b, int S) {
    if (a.n != b.n * S || S % 2 || S / 2 > EDGE) throw std::runtime_error("a sound of this length has no kernel");
    const int KB = a.c / 16, B = b.room() / 32, G = runs(B, b.c / 16), L = (B + G - 1) / G, n = b.n; const size_t pa = a.plane(), pb = b.plane(); const half* A = a.p; half* O = b.p;
    return launch<1, 0>(q, size_t(b.c / 16) * L, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const int id = int(it.get_global_linear_id()), c = id / L, b0 = id % L * G, b1 = b0 + G < B ? b0 + G : B; const half* W = w + size_t(c) * 4 * S * KB * 128; es::simd<float, 16> bi = loadf<16>(bias + c * 16);
        for (int block = b0; block < b1; block++) { es::simd<float, 512> acc = 0.0f; const int t0 = block * 32, m = n - t0 < 32 ? (n - t0 + 7) / 8 : 4;  // eights of moments that exist
            for (int k = 0; k < KB; k++)
#pragma nounroll
                for (int s = 0; s < 2 * S; s++) { es::simd<half, 128> u = loadh<128>(W + (size_t(s) * KB + k) * 128), v = loadh<128>(W + (size_t(s + 2 * S) * KB + k) * 128);
#pragma nounroll
                    for (int y = 0; y < m; y++) { es::simd<uint32_t, 64> x; const half* from = A + size_t(k) * pa + size_t((t0 + y * 8) * S + s - S / 2 + EDGE) * 16;
#pragma unroll
                        for (int i = 0; i < 8; i++) x.template select<8, 1>(i * 8) = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(from + size_t(i * S) * 16), es::properties{es::alignment<4>});
                        es::simd<half, 128> h = x.template bit_cast_view<half>(); acc.template select<64, 1>(y * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(y * 64)), u, h); acc.template select<64, 1>(256 + y * 64) = macs<float>(es::simd<float, 64>(acc.template select<64, 1>(256 + y * 64)), v, h); } }
#pragma unroll
            for (int t = 0; t < 32; t++) if (t0 + t < n) store16(O + size_t(c) * pb + size_t(t0 + t + EDGE) * 16, moment(acc, t) + bi); } });
}

class SoundParts {
public:
    size_t vram() const { return mem_.used; }
protected:
    struct Conv { half* w = nullptr; float* b = nullptr; int in = 0, out = 0; }; struct Curve { float *turns = nullptr, *share = nullptr; }; struct Unit { Curve s1, s2; Conv c1, c2; }; struct Stage { Curve s; Conv up; Unit u[3]; };
    static constexpr int GROW[5] = {10, 6, 4, 4, 2}, WIDTH[6] = {2048, 1024, 512, 256, 128, 128};
    SoundParts(sycl::queue& q, const std::string& path, int piece) : q_(q), mem_(q), way_(q), f_(path), piece_(piece) {}
    std::vector<float> weights(const std::string& n, size_t first, size_t rest) const { auto g = f_.floats(n + ".weight_g"), v = f_.floats(n + ".weight_v"); if (g.size() != first || v.size() != first * rest) throw std::runtime_error(n + " has an unexpected size");
        for (size_t i = 0; i < first; i++) { double s = 0; for (size_t k = 0; k < rest; k++) s += double(v[i * rest + k]) * v[i * rest + k]; const float m = float(g[i] / std::sqrt(s)); for (size_t k = 0; k < rest; k++) v[i * rest + k] *= m; } return v; }
    Conv conv(const std::string& n, int in, int out, int places) { const auto w = weights(n, size_t(out), size_t(in) * places); const int O = (out + 15) / 16 * 16, I = (in + 15) / 16 * 16; std::vector<float> m(size_t(O) * places * I, 0.0f); for (int o = 0; o < out; o++) for (int s = 0; s < places; s++) for (int k = 0; k < in; k++) m[(size_t(o) * places + s) * I + k] = w[(size_t(o) * in + k) * places + s];
        Conv c; c.w = mem_.put<half>(pack_half(m.data(), size_t(O), size_t(places) * I, false)); if (f_.find(n + ".bias")) { auto b = f_.floats(n + ".bias"); b.resize(size_t(O), 0.0f); c.b = mem_.put<float>(b); } c.in = in; c.out = out; return c; }
    Conv longer(const std::string& n, int in, int out, int S) { const auto w = weights(n, size_t(in), size_t(out) * 2 * S); std::vector<float> m(size_t(out) * 2 * S * in); for (int k = 0; k < in; k++) for (int o = 0; o < out; o++) for (int r = 0; r < S; r++) for (int j = 0; j < 2; j++) m[((size_t(o) * S + r) * 2 + j) * in + k] = w[(size_t(k) * out + o) * 2 * S + r + j * S];
        Conv c; c.w = mem_.put<half>(pack_half(m.data(), size_t(out), size_t(2 * S) * in, false)); c.b = mem_.put<float>(f_.floats(n + ".bias")); c.in = in; c.out = out; return c; }
    Curve curve(const std::string& n, int c) { auto a = f_.floats(n + ".alpha"), b = f_.floats(n + ".beta"); if (int(a.size()) != c || int(b.size()) != c) throw std::runtime_error(n + " has an unexpected size"); for (auto& v : a) v = float(std::exp(double(v)) / 3.14159265358979323846); for (auto& v : b) v = float(1 / (std::exp(double(v)) + 1e-9)); return {mem_.put<float>(a), mem_.put<float>(b)}; }
    sycl::queue& q_; Memory mem_; mutable Carrier way_; SafeTensors f_; int piece_;
};
class SoundDecoder : public SoundParts {
public:
    // piece: how many rows of music are decoded at once; the memory it takes is about 1.5 MB per row.
    static constexpr int OVER = 16;
    SoundDecoder(sycl::queue& q, const std::string& path, int piece = 512) : SoundParts(q, path, piece) {
        if (!f_.find("decoder.block.4.res_unit3.conv2.weight_g") || f_.at("decoder.conv1.weight_v").dims != std::vector<uint64_t>{2048, 64, 7}) throw std::runtime_error(path + " is not ACE-Step's sound decoder");
        in_ = conv("decoder.conv1", 64, 2048, 7);
        for (int i = 0; i < 5; i++) { const std::string p = "decoder.block." + std::to_string(i) + "."; stage_[i].s = curve(p + "snake1", WIDTH[i]); stage_[i].up = longer(p + "conv_t1", WIDTH[i], WIDTH[i + 1], GROW[i]);
            for (int k = 0; k < 3; k++) { const std::string u = p + "res_unit" + std::to_string(k + 1) + "."; auto& r = stage_[i].u[k]; const int C = WIDTH[i + 1]; r.s1 = curve(u + "snake1", C); r.c1 = conv(u + "conv1", C, C, 7); r.s2 = curve(u + "snake2", C); r.c2 = conv(u + "conv2", C, C, 1); } }
        end_ = curve("decoder.snake1", 128); out_ = conv("decoder.conv2", 128, 2, 7);
    }
    // rows: [n][64]. Gives [n * 1920][2]. done(share) may stop the work by returning false.
    std::vector<float> decode(const std::vector<float>& rows, const std::function<bool(float)>& done = {}) const {
        const int n = int(rows.size() / 64), most = std::min(n, piece_), step = piece_ - 2 * OVER; if (n < 1) throw std::runtime_error("no music to decode"); std::vector<float> all(size_t(n) * HOP * 2); Memory m(q_); half* room[3]; { Sound s{nullptr, 128, most * HOP}; Sound w{nullptr, 256, most * HOP / 2}, i{nullptr, 2048, most}; const size_t size = std::max({s.size(), w.size(), i.size()}); for (auto& r : room) r = m.dev<half>(size); }
        float* ears = m.dev<float>(size_t(most) * HOP * 2);
        for (int at = 0; at < n; at += step) { const int from = std::max(0, std::min(at - OVER, n - most)), first = at, last = std::min(n, at + step); run(&rows[size_t(from) * 64], most, room, ears);
            way_.down(ears + size_t(first - from) * HOP * 2, &all[size_t(first) * HOP * 2], size_t(last - first) * HOP * 2 * 4); if (done && !done(float(last) / n)) return {}; }
        for (float v : all) if (!std::isfinite(v)) throw std::runtime_error("the sound decoder met a value beyond fp16's range"); return all;
    }
private:
    void run(const float* rows, int n, half* room[3], float* ears) const {
        Sound a{room[0], 64, n}; std::vector<sycl::half> h(a.size(), sycl::half(0.0f)); for (int t = 0; t < n; t++) for (int c = 0; c < 64; c++) h[size_t(c / 16) * a.plane() + size_t(t + EDGE) * 16 + c % 16] = rows[size_t(t) * 64 + c]; way_.up(h.data(), a.p, h.size() * 2);
        half *x = room[1], *y = room[0], *z = room[2]; Sound s{x, 2048, n}; clear_ends(q_, s); convolve<7, To::Store>(q_, in_.w, in_.b, a, s);
        for (int i = 0; i < 5; i++) { auto& g = stage_[i]; Sound t{y, s.c, s.n}; clear_ends(q_, t); snake(q_, s, g.s.turns, g.s.share, t); Sound b{x, WIDTH[i + 1], s.n * GROW[i]}; clear_ends(q_, b); lengthen(q_, g.up.w, g.up.b, t, b, GROW[i]);
            Sound u{y, b.c, b.n}, v{z, b.c, b.n}; clear_ends(q_, u); clear_ends(q_, v); int apart = 1; for (auto& r : g.u) { snake(q_, b, r.s1.turns, r.s1.share, u); convolve<7, To::Store>(q_, r.c1.w, r.c1.b, u, v, apart); snake(q_, v, r.s2.turns, r.s2.share, u); convolve<1, To::Add>(q_, r.c2.w, r.c2.b, u, b); apart *= 3; } s = b; }
        Sound t{y, 128, s.n}; clear_ends(q_, t); snake(q_, s, end_.turns, end_.share, t); Sound o{z, 16, s.n}; convolve<7, To::Ears>(q_, out_.w, out_.b, t, o, 1, ears);
    }
    Conv in_, out_; Curve end_; Stage stage_[5];
};
// The other way round: sound to rows of music, 1,920 values of each channel to one row of 64. The most likely row is taken, where ACE-Step draws one close to it.
class SoundEncoder : public SoundParts {
    struct Part { Unit u[3]; Curve s; Conv down; };
public:
    static constexpr int OVER = 16;
    SoundEncoder(sycl::queue& q, const std::string& path, int piece = 512) : SoundParts(q, path, piece) {
        in_ = conv("encoder.conv1", 2, 128, 7); for (int i = 0; i < 5; i++) { const std::string p = "encoder.block." + std::to_string(i) + "."; const int C = WIDTH[5 - i]; auto& g = part_[i]; for (int k = 0; k < 3; k++) { const std::string u = p + "res_unit" + std::to_string(k + 1) + "."; auto& r = g.u[k]; r.s1 = curve(u + "snake1", C); r.c1 = conv(u + "conv1", C, C, 7); r.s2 = curve(u + "snake2", C); r.c2 = conv(u + "conv2", C, C, 1); }
            g.s = curve(p + "snake1", C); g.down = conv(p + "conv1", C, WIDTH[4 - i], 2 * GROW[4 - i]); }
        end_ = curve("encoder.snake1", 2048); out_ = conv("encoder.conv2", 2048, 128, 3);
    }
    // sound: [n][2], 48,000 per second. Gives a row of 64 for every 1,920 of them, the last filled up with silence. done(share) may stop the work by returning false.
    std::vector<float> encode(const std::vector<float>& sound, const std::function<bool(float)>& done = {}) const {
        const size_t have = sound.size() / 2; const int n = int((have + HOP - 1) / HOP), most = std::min(n, piece_), step = piece_ - 2 * OVER; if (n < 1) throw std::runtime_error("no sound to read"); std::vector<float> all(size_t(n) * 64); Memory m(q_); half* room[3]; { Sound s{nullptr, 128, most * HOP}, i{nullptr, 2048, most}, w{nullptr, 1024, most * 10}; for (auto& r : room) r = m.dev<half>(std::max({s.size(), i.size(), w.size()})); }
        for (int at = 0; at < n; at += step) { const int from = std::max(0, std::min(at - OVER, n - most)), last = std::min(n, at + step); const size_t first = size_t(from) * HOP; Sound a{room[0], 16, most * HOP}; std::vector<sycl::half> h(a.size(), sycl::half(0.0f)); for (size_t t = 0; t < size_t(most) * HOP && first + t < have; t++) for (int c = 0; c < 2; c++) h[(t + EDGE) * 16 + c] = sound[(first + t) * 2 + c]; way_.up(h.data(), a.p, h.size() * 2);
            const Sound o = run(a, room); std::vector<sycl::half> r(o.size()); way_.down(o.p, r.data(), r.size() * 2); for (int t = at; t < last; t++) for (int c = 0; c < 64; c++) all[size_t(t) * 64 + c] = r[size_t(c / 16) * o.plane() + size_t(t - from + EDGE) * 16 + c % 16]; if (done && !done(float(last) / n)) return {}; }
        for (float v : all) if (!std::isfinite(v)) throw std::runtime_error("the sound encoder met a value beyond fp16's range"); return all;
    }
private:
    Sound run(Sound a, half* room[3]) const {
        half *x = room[1], *y = room[0], *z = room[2]; Sound s{x, 128, a.n}; clear_ends(q_, s); convolve<7, To::Store>(q_, in_.w, in_.b, a, s);
        for (int i = 0; i < 5; i++) { auto& g = part_[i]; Sound u{y, s.c, s.n}, v{z, s.c, s.n}; clear_ends(q_, u); clear_ends(q_, v); int apart = 1; for (auto& r : g.u) { snake(q_, s, r.s1.turns, r.s1.share, u); convolve<7, To::Store>(q_, r.c1.w, r.c1.b, u, v, apart); snake(q_, v, r.s2.turns, r.s2.share, u); convolve<1, To::Add>(q_, r.c2.w, r.c2.b, u, s); apart *= 3; }
            snake(q_, s, g.s.turns, g.s.share, u); const int S = GROW[4 - i]; Sound b{x, WIDTH[4 - i], s.n / S}; clear_ends(q_, b); shorten(q_, g.down.w, g.down.b, u, b, S); s = b; }
        Sound t{y, 2048, s.n}; clear_ends(q_, t); snake(q_, s, end_.turns, end_.share, t); Sound o{z, 128, s.n}; convolve<3, To::Store>(q_, out_.w, out_.b, t, o); q_.wait_and_throw(); return o;
    }
    Conv in_, out_; Curve end_; Part part_[5];
};
} // namespace b4a::ace
