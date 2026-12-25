// The image encoder, sound encoder and speech output of LFM3 (Omni, VL and Audio), from the .mmproj file. Runs on the card or on the graphics unit inside the processor:
// B4A_DEVICE says which (auto, arc, xe). No XMX: the matrices stay in fp16, everything else is float, which is exact enough and fast enough for encoders of this size.
// All four networks have the same two kinds of layers as the language model: attention, and a short convolution, for images over the grid of patches.
//   image: 14 layers over patches of 16 x 16, then 2 x 2 patches become one row.   sound: a mel spectrogram, three convolutions that halve it, 17 layers, one row for 80 ms.
//   speech: a small network chooses 12 codes for every 80 ms, four at a time in random order; 8 layers turn them into a spectrum, and that becomes sound.
// Follows llama.cpp's tools/mtmd (lfm3vl.cpp, lfm3a.cpp, lfm3a-gen.cpp, mtmd-audio.cpp, mtmd-helper-gen.cpp; MIT).
#include "vision_api.h"
#include "arena.hpp"
#include "gguf.hpp"
#include <atomic>
#include <cmath>
#include <memory>
#include <random>
#include <thread>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

namespace es = sycl::ext::intel::esimd; using half = sycl::half;
namespace {
using b4a::Gguf;
template <class Fn> void spread(int n, Fn&& f) { std::atomic<int> next{0}; std::vector<std::thread> t; auto run = [&] { for (int i; (i = next++) < n;) f(i); }; for (int i = 0; i < std::min(n, 6) - 1; i++) t.emplace_back(run); run(); for (auto& x : t) x.join(); }

// ---- Kernels
// y[t][N] = x[t][K] w + bias; w: [N / 16][K / 16][16 k][16 n]. T rows at a time; the number of rows is rounded up to that.
template <int T> void matmul(sycl::queue& q, const half* w, const float* bias, const float* x, int K, int N, int rows, float* y, bool gelu) {
    q.parallel_for(sycl::nd_range<2>({size_t((rows + T - 1) / T), size_t(N / 16)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t t0 = it.get_group(0) * T, g = it.get_group(1); const half* W = w + g * K * 16; es::simd<float, 16 * T> acc = 0.f;
        for (int k = 0; k < K; k += 16) {
            es::simd<half, 256> b = es::block_load<half, 256>(W + size_t(k) * 16); es::simd<float, 16 * T> v;
#pragma unroll
            for (int t = 0; t < T; t++) v.template select<16, 1>(t * 16) = es::block_load<float, 16>(x + (t0 + t) * K + k);
#pragma unroll
            for (int i = 0; i < 16; i++) { es::simd<float, 16> r = b.template select<16, 1>(i * 16);
#pragma unroll
                for (int t = 0; t < T; t++) { es::simd<float, 16> s = v.template replicate_w<16, 1>(t * 16 + i); acc.template select<16, 1>(t * 16) += r * s; } }
        }
        es::simd<float, 16> c = 0.f; if (bias) c = es::block_load<float, 16>(bias + g * 16);
#pragma unroll
        for (int t = 0; t < T; t++) { es::simd<float, 16> v = acc.template select<16, 1>(t * 16) + c;
            if (gelu) { es::simd<float, 16> z = es::abs(v) * 0.70710678f, u = es::inv(z * 0.3275911f + 1.0f), e = es::exp(es::max(es::simd<float, 16>(-z * z), es::simd<float, 16>(-86.0f)));  // the exact function; Abramowitz and Stegun 7.1.26: right to 1.5e-7
                z = ((((u * 1.061405429f - 1.453152027f) * u + 1.421413741f) * u - 0.284496736f) * u + 0.254829592f) * u * e * v * 0.5f; es::simd<float, 16> up = v - z; z.merge(up, v > 0.0f); v = z; }
            es::block_store(y + (t0 + t) * N + g * 16, v); }
    });
}
// out = (x - mean) / size * w + b, without b: x / size * w. add: out += that. step: how far apart the weights of two rows lie, 0: all have the same.
void norm(sycl::queue& q, const float* x, const float* w, const float* b, float eps, int E, int rows, float* out, bool add = false, int step = 0) {
    q.parallel_for(sycl::nd_range<1>(rows, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        const size_t t = it.get_group(0); const float* r = x + t * E; float* o = out + t * E; const float* W = w + t * step; float mean = 0;
        if (b) { es::simd<float, 64> s = 0.f; for (int i = 0; i < E; i += 64) s += es::block_load<float, 64>(r + i); mean = es::reduce<float>(s, std::plus<>()) / E; }
        es::simd<float, 64> z = 0.f; for (int i = 0; i < E; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(r + i) - mean; z += a * a; } const float f = es::rsqrt(es::reduce<float>(z, std::plus<>()) / E + eps);
        for (int i = 0; i < E; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(r + i) - mean, m = es::block_load<float, 64>(W + i); a *= m; a *= f; if (b) a += es::block_load<float, 64>(b + i); if (add) a += es::block_load<float, 64>(o + i); es::block_store(o + i, a); }
    });
}
enum class Two { Add, Silu, Mul };  // x + y, x silu(y), x y
void pairwise(sycl::queue& q, Two what, const float* x, const float* y, size_t n, float* out) {
    q.parallel_for(sycl::nd_range<1>((n + 255) / 256, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t at = it.get_group(0) * 256;
#pragma unroll
        for (int i = 0; i < 256; i += 64) { es::simd<float, 64> a = es::block_load<float, 64>(x + at + i), b = es::block_load<float, 64>(y + at + i); if (what == Two::Add) a += b; else if (what == Two::Mul) a *= b; else { es::simd<float, 64> e = es::exp2(es::simd<float, 64>(es::min(es::simd<float, 64>(b * -1.4426950408889634f), es::simd<float, 64>(120.f)))); a *= b / (e + 1.f); } es::block_store(out + at + i, a); } });
}
void silu(sycl::queue& q, float* x, size_t n) { q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) { x[i] = x[i] / (1.f + sycl::exp(-x[i])); }); }
// Each head: an RMS norm, then the turn to its position. cs: [row][D / 2 cosines, D / 2 sines]
template <int D> void turn(sycl::queue& q, float* x, const float* w, float eps, const float* cs, int heads, int rows) {
    q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(heads)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        float* p = x + (it.get_group(0) * heads + it.get_group(1)) * D; es::simd<float, D> v = es::block_load<float, D>(p), n = es::block_load<float, D>(w), r = es::block_load<float, D>(cs + it.get_group(0) * D), z = v * v; v *= n; v *= float(es::rsqrt(es::reduce<float>(z, std::plus<>()) / D + eps));
        es::simd<float, D / 2> a = v.template select<D / 2, 1>(0), b = v.template select<D / 2, 1>(D / 2), c = r.template select<D / 2, 1>(0), s = r.template select<D / 2, 1>(D / 2); v.template select<D / 2, 1>(0) = a * c - b * s; v.template select<D / 2, 1>(D / 2) = b * c + a * s; es::block_store(p, v); });
}
// Rows at .. at + rows - 1 ask; k and v: [row][KH][D], n rows of them. window: how many rows one sees, itself the last of them; 0: all n. gate: [row][gates], or null.
template <int D> void attend(sycl::queue& q, const float* qs, const float* k, const float* v, int at, int rows, int n, int H, int KH, int window, const float* gate, int gates, float* out) {
    const float scale = 1.f / std::sqrt(float(D));
    q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(H)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const int t = it.get_group(0), h = it.get_group(1), p = at + t, lo = window && p + 1 > window ? p + 1 - window : 0, end = window ? p + 1 : n; const size_t wide = size_t(KH) * D, kh = size_t(h / (H / KH)) * D;
        es::simd<float, D> Q = es::block_load<float, D>(qs + (size_t(t) * H + h) * D) * scale, acc = 0.f; float best = -1e30f, sum = 0;
        for (int j = lo; j < end; j += 16) { es::simd<float, 16> s = -1e30f; const int m = end - j < 16 ? end - j : 16;
            for (int i = 0; i < m; i++) { es::simd<float, D> r = es::block_load<float, D>(k + size_t(j + i) * wide + kh); r *= Q; s[i] = es::reduce<float>(r, std::plus<>()); }
            const float top = es::hmax<float>(s); if (top > best) { const float d = best - top; es::simd<float, 1> less = es::exp2(es::simd<float, 1>((d < -80.f ? -80.f : d) * 1.4426950408889634f)); acc *= float(less[0]); sum *= float(less[0]); best = top; }
            es::simd<float, 16> e = es::exp2(es::max(es::simd<float, 16>((s - best) * 1.4426950408889634f), es::simd<float, 16>(-120.f)));
            for (int i = 0; i < m; i++) { const float w = e[i]; es::simd<float, D> r = es::block_load<float, D>(v + size_t(j + i) * wide + kh); acc += r * w; sum += w; } }
        float f = 1.f / sum; if (gate) { es::simd<float, 1> g(gate + size_t(t) * gates + h), e = es::exp2(es::simd<float, 1>(g * -1.4426950408889634f)); f /= 1.f + float(e[0]); }
        acc *= f; es::block_store(out + (size_t(t) * H + h) * D, acc); });
}
// The short convolution over the rows before (taps > 0), or over the 3 x 3 patches around (taps 0, a grid of w x h). in: [row][b, c, x], out = c * conv(b x). keep: the products b x, from row 0 on
void convolve(sycl::queue& q, const float* in, float* keep, const float* taps, int n_taps, int at, int rows, int E, int gw, int gh, float* out) {
    q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(E / 128)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { const size_t t = it.get_group(0), s = it.get_group(1) * 128; const float* r = in + t * 3 * E + s; es::simd<float, 128> b = es::block_load<float, 128>(r), x = es::block_load<float, 128>(r + 2 * E); es::block_store(keep + (at + t) * E + s, es::simd<float, 128>(b * x)); });
    q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(E / 128)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { const int t = it.get_group(0), s = it.get_group(1) * 128; es::simd<float, 128> a = 0.f;
        auto take = [&](int from, int k) SYCL_ESIMD_FUNCTION { es::simd<float, 128> u = es::block_load<float, 128>(keep + size_t(from) * E + s), v = es::block_load<float, 128>(taps + size_t(k) * E + s); a += u * v; };
        if (n_taps) { for (int k = 0; k < n_taps; k++) { const int p = at + t - (n_taps - 1 - k); if (p >= 0) take(p, k); } }
        else { const int x = t % gw, y = t / gw; for (int dy = -1; dy < 2; dy++) for (int dx = -1; dx < 2; dx++) if (x + dx >= 0 && x + dx < gw && y + dy >= 0 && y + dy < gh) take(t + dy * gw + dx, (dy + 1) * 3 + dx + 1); }
        es::simd<float, 128> c = es::block_load<float, 128>(in + (size_t(t) * 3 + 1) * E + s); es::block_store(out + size_t(t) * E + s, es::simd<float, 128>(a * c)); });
}

// ---- Sound and spectra, on the CPU
constexpr double PI = 3.14159265358979323846;
struct Hearing {  // log mel spectrum: 128 bands, a window of 400 samples every 160
    static constexpr int WIN = 400, HOP = 160, BINS = 201, MEL = 128; std::vector<float> co, si, hann, bank;
    Hearing() : co(BINS * WIN), si(BINS * WIN), hann(WIN), bank(MEL * BINS) {
        for (int i = 0; i < WIN; i++) hann[i] = float(0.5 * (1 - std::cos(2 * PI * i / WIN))); for (int k = 0; k < BINS; k++) for (int i = 0; i < WIN; i++) { const double a = 2 * PI * (k * i % WIN) / WIN; co[k * WIN + i] = float(std::cos(a)) * hann[i]; si[k * WIN + i] = float(std::sin(a)) * hann[i]; }
        const double slope = 3 / 200.0, knee = 1000 * slope, step = std::log(6.4) / 27; auto to = [&](double f) { return f < 1000 ? f * slope : knee + std::log(f / 1000) / step; }; auto from = [&](double m) { return m < knee ? m / slope : 1000 * std::exp((m - knee) * step); };  // Slaney's scale
        const double top = to(8000); for (int m = 0; m < MEL; m++) { const double l = from(top * m / (MEL + 1)), c = from(top * (m + 1) / (MEL + 1)), r = from(top * (m + 2) / (MEL + 1)); for (int k = 0; k < BINS; k++) { const double f = k * 40.0, w = f >= l && f <= c ? (f - l) / (c - l) : f > c && f <= r ? (r - f) / (r - c) : 0; bank[m * BINS + k] = float(w * 2 / (r - l)); } }
    }
    static int frames(int n) { return n <= WIN ? 1 : (n - WIN + HOP - 1) / HOP + 1; }
    std::vector<float> operator()(const float* pcm, int n) const {  // [frame][band]
        const int F = frames(n); std::vector<float> out(size_t(F) * MEL); spread((F + 31) / 32, [&](int g) { float x[WIN], p[BINS]; for (int f = g * 32; f < std::min(F, g * 32 + 32); f++) { for (int i = 0; i < WIN; i++) { const int64_t at = int64_t(f) * HOP + i; x[i] = at < n ? pcm[at] : 0.f; }
            for (int k = 0; k < BINS; k++) { const float *c = &co[k * WIN], *s = &si[k * WIN]; float re = 0, im = 0; for (int i = 0; i < WIN; i++) { re += c[i] * x[i]; im += s[i] * x[i]; } p[k] = re * re + im * im; }
            for (int m = 0; m < MEL; m++) { double s = 0; for (int k = 0; k < BINS; k++) s += double(p[k]) * bank[m * BINS + k]; out[size_t(f) * MEL + m] = (float(std::log10(std::max(s, 1e-12))) + 4) / 4; } } }); return out; }
};
struct Sounding {  // the inverse transform: windows of 1,280 samples every 320, added up
    static constexpr int WIN = 1280, HOP = 320, BINS = 641; std::vector<float> co, hann, sum, weight; int skip = 0;
    Sounding() : co(WIN), hann(WIN) { for (int i = 0; i < WIN; i++) { co[i] = float(std::cos(2 * PI * i / WIN)); hann[i] = float(0.5 * (1 - std::cos(2 * PI * i / WIN))); } reset(); }
    void reset() { sum.assign(WIN, 0.f); weight.assign(WIN, 0.f); skip = (WIN - HOP) / 2; }
    int shift(float* out) { int n = 0; for (int i = 0; i < HOP; i++) { const float v = weight[i] > 1e-8f ? sum[i] / weight[i] : sum[i]; if (skip) skip--; else out[n++] = v; } std::copy(sum.begin() + HOP, sum.end(), sum.begin()); std::fill(sum.end() - HOP, sum.end(), 0.f); std::copy(weight.begin() + HOP, weight.end(), weight.begin()); std::fill(weight.end() - HOP, weight.end(), 0.f); return n; }
    int frame(const float* polar, float* out) {  // logs of the sizes, then the angles
        float re[WIN], im[WIN]; for (int j = 0; j < BINS; j++) { const float m = std::exp(polar[j]); re[j] = m * std::cos(polar[BINS + j]); im[j] = m * std::sin(polar[BINS + j]); } for (int j = 1; j < BINS - 1; j++) { re[WIN - j] = re[j]; im[WIN - j] = -im[j]; }
        // 1,280 = 5 x 256: five interleaved parts by the usual halving, then together
        std::vector<float> a(size_t(WIN) * 2); for (int p = 0; p < 5; p++) { float *r = &a[size_t(p) * 512], *i = r + 256; for (int k = 0; k < 256; k++) { int z = 0; for (int b = 0; b < 8; b++) z |= (k >> b & 1) << (7 - b); r[z] = re[k * 5 + p]; i[z] = im[k * 5 + p]; }
            for (int len = 2; len <= 256; len *= 2) for (int s = 0; s < 256; s += len) for (int k = 0; k < len / 2; k++) { const int t = k * (WIN / len); const float c = co[t], n = co[(t + WIN * 3 / 4) % WIN]; float &ar = r[s + k], &ai = i[s + k], &br = r[s + k + len / 2], &bi = i[s + k + len / 2]; const float x = br * c - bi * n, y = br * n + bi * c; br = ar - x; bi = ai - y; ar += x; ai += y; } }
        for (int n = 0; n < WIN; n++) { float v = 0; for (int p = 0; p < 5; p++) { const int t = p * n % WIN; v += a[size_t(p) * 512 + n % 256] * co[t] - a[size_t(p) * 512 + 256 + n % 256] * co[(t + WIN * 3 / 4) % WIN]; } sum[n] += v / WIN * hann[n]; weight[n] += hann[n] * hann[n]; }
        return shift(out); }
    int rest(float* out) { int n = 0; for (int i = 0; i < 3; i++) n += shift(out + n); n = std::max(0, n - (WIN - HOP) / 2); reset(); return n; }
};

struct Media {
    struct Mat { half* w = nullptr; float* b = nullptr; int K = 0, N = 0; };  // N is rounded up to a multiple of 16
    struct Layer { Mat in, k, v, out, heads, up, gate, down; float *n1, *n2, *p1 = nullptr, *p2 = nullptr, *qn = nullptr, *kn = nullptr, *taps = nullptr, *A = nullptr, *B = nullptr; };  // A, B: keys and values, or the products of the convolution
    struct Tower { std::vector<Layer> L; int E = 0, FF = 0, H = 0, KH = 0, taps = 0, window = 0; };
    sycl::queue q; Gguf g; int can = 0, most; std::vector<void*> owned; uint64_t bytes = 0; static constexpr float EPS = 1e-5f; static constexpr int CAP = 2048, CHUNK = 128, CB = 12;
    int room = 0; float *X = nullptr, *Y, *THREE, *Q, *G, *U, *KK, *VV, *CS, *HG, *pin;  // work space for `room` rows
    template <class T> T* take(size_t n, bool host = false) { T* p = host ? sycl::aligned_alloc_host<T>(4096, n, q) : sycl::aligned_alloc_device<T>(4096, n, q); if (!p) throw std::runtime_error("no memory for the image and sound network"); owned.push_back(p); if (!host) bytes += n * sizeof(T); return p; }

    // ---- Loading
    std::vector<float> floats(const std::string& name, uint64_t n) {
        const auto& t = g.at(name); uint64_t k = 1; for (auto d : t.dims) k *= d; if (k != n) throw std::runtime_error(name + " has an unexpected size"); std::vector<float> f(n);
        if (t.type == 0) g.read(t.offset, f.data(), n * 4); else if (t.type == 1 || t.type == 30) { std::vector<uint16_t> h(n); g.read(t.offset, h.data(), n * 2); spread(int((n + 65535) / 65536), [&](int c) { for (uint64_t i = uint64_t(c) * 65536; i < std::min(n, uint64_t(c + 1) * 65536); i++) if (t.type == 1) f[i] = float(sycl::bit_cast<half>(h[i])); else { const uint32_t u = uint32_t(h[i]) << 16; std::memcpy(&f[i], &u, 4); } }); }
        else throw std::runtime_error(name + ": the file must be BF16, F16 or F32"); return f; }
    float* send(const std::vector<float>& f, size_t pad = 0) { const size_t n = std::max(pad, (f.size() + 63) / 64 * 64); std::vector<float> z(n); std::copy(f.begin(), f.end(), z.begin()); float* p = take<float>(n); q.memcpy(p, z.data(), n * 4).wait(); return p; }
    float* vec(const std::string& name, uint64_t n) { return send(floats(name, n)); }
    Mat pack(const float* f, int K, int N0, const std::vector<float>* bias = nullptr) {
        if (K % 16) throw std::runtime_error("a matrix of an unexpected shape"); Mat m; m.K = K; m.N = (N0 + 15) / 16 * 16; const size_t n = size_t(K) * m.N; std::vector<half> w(n); spread(m.N / 16, [&](int s) { half* o = &w[size_t(s) * K * 16]; for (int j = 0; j < 16 && s * 16 + j < N0; j++) { const float* r = f + size_t(s * 16 + j) * K; for (int k = 0; k < K; k++) o[k * 16 + j] = half(r[k]); } });
        m.w = take<half>(n); q.memcpy(m.w, w.data(), n * 2).wait(); if (bias) m.b = send(*bias, m.N); return m; }
    Mat mat(const std::string& name, int K, int N, bool bias = false) { auto f = floats(name + ".weight", uint64_t(K) * N); std::vector<float> b; if (bias) b = floats(name + ".bias", N); return pack(f.data(), K, N, bias ? &b : nullptr); }
    // Convolution weights [E][taps] become [tap][E].
    float* flip(const std::string& name, int taps, int E) { auto f = floats(name, uint64_t(taps) * E); std::vector<float> o(f.size()); for (int e = 0; e < E; e++) for (int k = 0; k < taps; k++) o[size_t(k) * E + e] = f[size_t(e) * taps + k]; return send(o); }
    Tower tower(const std::string& p, int layers, int E, int FF, int H, int taps, int window, bool own) {
        Tower t; t.E = E; t.FF = FF; t.H = H; t.taps = taps; t.window = window;
        for (int i = 0; i < layers; i++) { const std::string s = p + "blk." + std::to_string(i) + "."; Layer l{}; auto opt = [&](const char* n) { return g.has(s + n) ? vec(s + n, E) : nullptr; }; l.n1 = vec(s + "ln1.weight", E); l.n2 = vec(s + "ln2.weight", E); l.p1 = opt("attn_post_norm.weight"); l.p2 = opt("ffn_post_norm.weight"); l.up = mat(s + "ffn_up", E, FF); l.gate = mat(s + "ffn_gate", E, FF); l.down = mat(s + "ffn_down", FF, E);
            if (g.has(s + "attn_q.weight")) { const int D = E / H, kv = int(g.at(s + "attn_k.weight").dims[1]); t.KH = kv / D; l.in = mat(s + "attn_q", E, E); l.k = mat(s + "attn_k", E, kv); l.v = mat(s + "attn_v", E, kv); l.out = mat(s + "attn_out", E, E); l.qn = vec(s + "attn_q_norm.weight", D); l.kn = vec(s + "attn_k_norm.weight", D); if (g.has(s + "attn_gate.weight")) l.heads = mat(s + "attn_gate", E, H); if (own) { l.A = take<float>(size_t(CAP + 32) * kv); l.B = take<float>(size_t(CAP + 32) * kv); } }
            else { const bool grid = !taps; l.in = mat(s + (grid ? "conv2d_in_proj" : "conv_pw1"), E, 3 * E); l.out = mat(s + (grid ? "conv2d_out_proj" : "conv_pw2"), E, E); l.taps = flip(s + (grid ? "conv2d_spatial.weight" : "conv_dw.weight"), grid ? 9 : taps, E); if (own) l.A = take<float>(size_t(CAP + 32) * E); }
            t.L.push_back(l); }
        return t; }

    // ---- Running
    void mul(const Mat& m, const float* x, int rows, float* y, bool gelu = false) { rows == 1 ? matmul<1>(q, m.w, m.b, x, m.K, m.N, 1, y, gelu) : matmul<8>(q, m.w, m.b, x, m.K, m.N, rows, y, gelu); }
    template <int D> void attention(const Tower& t, const Layer& l, int rows, int at, float* K, float* V) { turn<D>(q, Q, l.qn, EPS, CS, t.H, rows); turn<D>(q, K + size_t(at) * t.KH * D, l.kn, EPS, CS, t.KH, rows); attend<D>(q, Q, K, V, at, rows, at + rows, t.H, t.KH, t.window, l.heads.w ? HG : nullptr, l.heads.N, THREE); }
    // X: the rows. at: where they stand in the layers' own memory (0 without one). CS holds their turns.
    void run(const Tower& t, int rows, int at = 0, int gw = 0, int gh = 0) {
        for (auto& l : t.L) {
            norm(q, X, l.n1, nullptr, EPS, t.E, rows, Y);
            if (l.k.w) { const int kv = l.k.N; float *K = l.A ? l.A : KK, *V = l.B ? l.B : VV; mul(l.in, Y, rows, Q); mul(l.k, Y, rows, K + size_t(at) * kv); mul(l.v, Y, rows, V + size_t(at) * kv); if (l.heads.w) mul(l.heads, Y, rows, HG);
                switch (t.E / t.H) { case 32: attention<32>(t, l, rows, at, K, V); break; case 64: attention<64>(t, l, rows, at, K, V); break; case 96: attention<96>(t, l, rows, at, K, V); break; default: throw std::runtime_error("no kernel for this many values per head"); } mul(l.out, THREE, rows, Y); }
            else { mul(l.in, Y, rows, THREE); convolve(q, THREE, l.A ? l.A : KK, l.taps, t.taps, at, rows, t.E, gw, gh, Q); mul(l.out, Q, rows, Y); }
            if (l.p1) norm(q, Y, l.p1, nullptr, EPS, t.E, rows, X, true); else pairwise(q, Two::Add, X, Y, size_t(rows) * t.E, X);
            norm(q, X, l.n2, nullptr, EPS, t.E, rows, Y); mul(l.up, Y, rows, U); mul(l.gate, Y, rows, G); pairwise(q, Two::Silu, U, G, size_t(rows) * t.FF, U); mul(l.down, U, rows, Y);
            if (l.p2) norm(q, Y, l.p2, nullptr, EPS, t.E, rows, X, true); else pairwise(q, Two::Add, X, Y, size_t(rows) * t.E, X); }
    }
    void turns(float* o, int D, int first, int rows) { for (int r = 0; r < rows; r++) for (int k = 0; k < D / 2; k++) { const double a = (first + r) * std::pow(1e6, -2.0 * k / D); o[size_t(r) * D + k] = float(std::cos(a)); o[size_t(r) * D + D / 2 + k] = float(std::sin(a)); } }

    // ---- Images
    Tower eye; Mat patch, m0, m2; float *first = nullptr, *mn, *mb;
    void see(const uint8_t* rgb, int w, int h, float* out) {
        if (!(can & 1)) throw std::runtime_error("this model does not see images"); if (w < 32 || h < 32 || w % 32 || h % 32 || w > 65536 || h > 65536 || int64_t(w / 32) * (h / 32) > most) throw std::runtime_error("the image has a bad size, or is larger than --image-tokens allows");
        const int px = w / 16, py = h / 16, n = px * py, E = eye.E; spread(py, [&](int Y) { for (int Z = 0; Z < px; Z++) { float* p = pin + (size_t(Y) * px + Z) * 768; for (int c = 0; c < 3; c++) for (int y = 0; y < 16; y++) for (int x = 0; x < 16; x++) p[(c * 16 + y) * 16 + x] = rgb[(size_t(Y * 16 + y) * w + Z * 16 + x) * 3 + c] / 127.5f - 1.f; } });
        q.memcpy(THREE, pin, size_t(n) * 768 * 4).wait(); mul(patch, THREE, n, Y); norm(q, Y, first, nullptr, EPS, E, n, X);
        for (int r = 0; r < n; r++) for (int k = 0; k < 32; k++) { const double a = (k < 16 ? r / px : r % px) * std::pow(1e6, -2.0 * (k % 16) / 32); pin[size_t(r) * 64 + k] = float(std::cos(a)); pin[size_t(r) * 64 + 32 + k] = float(std::sin(a)); } q.memcpy(CS, pin, size_t(n) * 64 * 4).wait();
        run(eye, n, 0, px, py); norm(q, X, mn, mb, 1e-6f, E, n, Y); const float* y = Y; float* t = THREE; q.parallel_for(sycl::range<2>(size_t(n), size_t(E)), [=](sycl::id<2> i) { const int r = int(i[0]), Z = r % px, V = r / px; t[(size_t(V / 2) * (px / 2) + Z / 2) * 4 * E + size_t(V % 2 * 2 + Z % 2) * E + i[1]] = y[size_t(r) * E + i[1]]; });  // four patches side by side
        mul(m0, THREE, n / 4, U, true); mul(m2, U, n / 4, Y); q.memcpy(pin, Y, size_t(n / 4) * 2048 * 4).wait_and_throw(); std::memcpy(out, pin, size_t(n / 4) * 2048 * 4); }

    // ---- Recordings
    Tower ear; std::unique_ptr<Hearing> mel; float *cw[3], *cb[5], *F0 = nullptr, *F1; Mat pw[2], pre, a1, a3; float *an, *ab, *last;
    static int rows_of(int samples) { const int f = Hearing::frames(samples); return ((((f + 1) / 2) + 1) / 2 + 1) / 2; }
    // Halves time and bands: every channel with its own 3 x 3 weights. in: [time][band][256], for the first one [time][band]
    void halve(const float* in, int T, int B, const float* w, const float* bias, bool one, float* out) { const int OT = (T + 1) / 2, OB = B / 2; q.parallel_for(sycl::nd_range<2>({size_t(OT), size_t(OB)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL { const int t = it.get_group(0), b = it.get_group(1); es::simd<float, 256> a = es::block_load<float, 256>(bias);
            for (int db = 0; db < 3; db++) for (int dt = 0; dt < 3; dt++) { const int x = t * 2 + dt - 1, y = b * 2 + db - 1; if (x < 0 || x >= T || y < 0 || y >= B) continue; es::simd<float, 256> v = es::block_load<float, 256>(w + (db * 3 + dt) * 256); const size_t at = size_t(x) * B + y; if (one) { es::simd<float, 1> s(in + at); a += v * float(s[0]); } else { es::simd<float, 256> u = es::block_load<float, 256>(in + at * 256); a += v * u; } } es::block_store(out + (size_t(t) * OB + b) * 256, a); }); }
    void hear(const float* pcm, int samples, float* out) {
        if (!(can & 2)) throw std::runtime_error("this model does not hear"); if (samples < 1) throw std::runtime_error("the recording is empty"); const int n = rows_of(samples), E = ear.E, BANDS = Hearing::MEL; if (n > room) throw std::runtime_error("the recording is too long: at most " + std::to_string(room * 8 / 100) + " s at a time");
        const auto m = (*mel)(pcm, samples); const int frames = int(m.size() / BANDS);
        for (int a = 0; a < n; a += CHUNK) {  // pieces with 8 frames more on each side, whose rows are not used
            const int b = std::min(n, a + CHUNK), f0 = std::max(0, a * 8 - 8), f1 = std::min(frames, b * 8 + 8), T = f1 - f0, drop = a - f0 / 8, T1 = (T + 1) / 2, T2 = (T1 + 1) / 2, T3 = (T2 + 1) / 2; std::memcpy(pin, &m[size_t(f0) * BANDS], size_t(T) * BANDS * 4); q.memcpy(F1, pin, size_t(T) * BANDS * 4).wait();
            halve(F1, T, 128, cw[0], cb[0], true, F0); silu(q, F0, size_t(T1) * 64 * 256); halve(F0, T1, 64, cw[1], cb[1], false, F1); mul(pw[0], F1, T2 * 32, F0); silu(q, F0, size_t(T2) * 32 * 256); halve(F0, T2, 32, cw[2], cb[3], false, F1); mul(pw[1], F1, T3 * 16, F0); silu(q, F0, size_t(T3) * 16 * 256);
            const float* s = F0; float* d = F1; const int R = b - a; q.parallel_for(sycl::range<2>(size_t(R), 4096), [=](sycl::id<2> i) { d[i[0] * 4096 + i[1]] = s[((i[0] + drop) * 16 + i[1] % 16) * 256 + i[1] / 16]; }); mul(pre, F1, R, F0); q.memcpy(X + size_t(a) * E, F0, size_t(R) * E * 4).wait_and_throw(); }
        turns(pin, E / ear.H, 0, n); q.memcpy(CS, pin, size_t(n) * (E / ear.H) * 4).wait(); run(ear, n); norm(q, X, last, nullptr, EPS, E, n, Y); norm(q, Y, an, ab, 1e-5f, E, n, X); mul(a1, X, n, U, true); mul(a3, U, n, Y); q.memcpy(pin, Y, size_t(n) * 2048 * 4).wait_and_throw(); std::memcpy(out, pin, size_t(n) * 2048 * 4); }

    // ---- Speech
    Tower code, wave; Mat from_state, table[CB], level, into, polar; std::vector<float> codes_in, codes_out, hole, levels; float *on, *hn, *wn, *H0 = nullptr; int V = 0; float temp0 = 0.4f, penalty = 1.2f, temp = 0; int top_k = 0, last_n = 64, at = 0, count = 0; std::mt19937 rng; std::vector<int> said; Sounding sounding; bool speaking = false;
    void start(double t, unsigned seed) { if (!(can & 4)) throw std::runtime_error("this model does not speak"); temp = t < 0 ? temp0 : float(t); rng.seed(seed); said.clear(); at = count = 0; sounding.reset(); speaking = true; }
    int choose(float* l, int cb) {
        const int n = int(said.size() / CB); if (penalty > 1) { std::vector<bool> seen(V); for (int f = std::max(0, n - last_n); f < n; f++) { const int c = said[size_t(f) * CB + cb]; if (!seen[c]) { seen[c] = true; l[c] = l[c] > 0 ? l[c] / penalty : l[c] * penalty; } } }
        const float top = *std::max_element(l, l + V); if (temp <= 0) return int(std::find(l, l + V, top) - l); float least = -1e30f; if (top_k > 0 && top_k < V) { std::vector<float> s(l, l + V); std::nth_element(s.begin(), s.begin() + top_k - 1, s.end(), std::greater<float>()); least = s[top_k - 1]; }
        std::vector<double> p(V); double sum = 0; for (int i = 0; i < V; i++) sum += p[i] = l[i] < least ? 0 : std::exp(double(l[i] - top) / temp); double r = std::uniform_real_distribution<double>(0, sum)(rng); for (int i = 0; i < V; i++) if ((r -= p[i]) <= 0 && p[i] > 0) return i; return int(std::find(l, l + V, top) - l); }
    bool step(const float* hidden, float* back, float* pcm, int* samples) {
        if (!speaking) throw std::runtime_error("no speech was begun"); *samples = 0; const int E = code.E; int order[CB], c[CB]; for (int i = 0; i < CB; i++) { c[i] = -1; order[i] = i; std::swap(order[i], order[rng() % (i + 1)]); }
        std::memcpy(pin, hidden, 2048 * 4); q.memcpy(Q, pin, 2048 * 4).wait(); mul(from_state, Q, 1, H0);  // [12][1024]
        for (int go = 0, k = 0; go < 3; go++) {
            for (int i = 0; i < CB; i++) std::memcpy(pin + size_t(i) * E, c[i] < 0 ? hole.data() : &codes_in[(size_t(i) * V + c[i]) * E], size_t(E) * 4); q.memcpy(X, pin, size_t(CB) * E * 4).wait(); pairwise(q, Two::Add, X, H0, size_t(CB) * E, X); turns(pin, E / code.H, 0, CB); q.memcpy(CS, pin, size_t(CB) * (E / code.H) * 4).wait();
            run(code, CB); norm(q, X, on, nullptr, EPS, E, CB, Y); norm(q, Y, hn, nullptr, EPS, E, CB, X, false, E); const int R = table[0].N; for (int j = 0; j < 4; j++) mul(table[order[k + j]], X + size_t(order[k + j]) * E, 1, U + size_t(j) * R); q.memcpy(pin, U, size_t(R) * 4 * 4).wait_and_throw();
            for (int j = 0; j < 4; j++, k++) c[order[k]] = choose(pin + size_t(j) * R, order[k]); }
        for (int x : c) if (x == V - 1) return true; said.insert(said.end(), c, c + CB); std::fill(back, back + 2048, 0.f); for (int i = 0; i < CB; i++) { const float* r = &codes_out[(size_t(i) * V + c[i]) * 2048]; for (int e = 0; e < 2048; e++) back[e] += r[e]; }
        sound(c, pcm, samples); return false; }
    // The codes as sound: six rows for a step.
    void sound(const int* c, float* pcm, int* samples) {
        if (!speaking) throw std::runtime_error("no speech was begun"); *samples = 0; for (int i = 0; i < CB; i++) if (c[i] < 0 || c[i] >= V - 1) throw std::runtime_error("a code out of range");
        for (int i = 0; i < CB; i++) std::memcpy(pin + i * 4, &levels[size_t(c[i]) * 4], 16); q.memcpy(Q, pin, 48 * 4).wait(); mul(level, Q, 1, Y); mul(into, Y, 1, Q); const int W = wave.E; const float* s = Q; float* x = X; q.parallel_for(sycl::range<1>(size_t(W) * 6), [=](sycl::id<1> i) { x[i] = s[i % W]; });
        if (at + 6 > CAP) { const int stay = 48; for (auto& l : wave.L) for (float* p : {l.A, l.B}) if (p) { const size_t r = l.k.w ? l.k.N : W; q.memcpy(p, p + (at - stay) * r, stay * r * 4); } at = stay; }  // stay: more than the window of 30 and the 6 rows of a convolution
        turns(pin, W / wave.H, count, 6); q.memcpy(CS, pin, size_t(6) * (W / wave.H) * 4).wait(); run(wave, 6, at); at += 6; count += 6; norm(q, X, wn, nullptr, EPS, W, 6, Y); mul(polar, Y, 6, U); q.memcpy(pin, U, size_t(polar.N) * 6 * 4).wait_and_throw(); for (int i = 0; i < 6; i++) *samples += sounding.frame(pin + size_t(i) * polar.N, pcm + *samples); }
    void stop(float* pcm, int* samples) { *samples = speaking && count ? sounding.rest(pcm) : 0; speaking = false; }

    static sycl::device pick(const char* path) {
        const char* wish = std::getenv("B4A_DEVICE"); const std::string on = wish ? wish : "auto";
        for (const bool card : {true, false}) for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) { if (!d.is_gpu() || d.has(sycl::aspect::ext_intel_matrix) != card || on == (card ? "xe" : "arc") || (card && on == "auto" && b4a::free_vram(sycl::queue(d)) < Gguf(path).file_size + 4 * b4a::GiB)) continue; return d; }
        throw std::runtime_error("no Intel graphics unit with room for the image and sound network found"); }
    Media(const char* path, int most_) : q(pick(path), [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{}), g(path), most(most_) { try { load(); } catch (...) { release(); throw; } }
    void load() {
        auto num = [&](const char* k, int64_t d) { auto i = g.ints.find(k); return i == g.ints.end() ? int(d) : int(i->second); }; auto word = [&](const char* k) { auto i = g.strs.find(k); return i == g.strs.end() ? std::string() : i->second; };
        const std::string sees = word("clip.vision.projector_type").empty() ? word("clip.projector_type") : word("clip.vision.projector_type");
        if (sees == "lfm3vl") { can |= 1; const int E = num("clip.vision.embedding_length", 0); eye = tower("v.", num("clip.vision.block_count", 0), E, num("clip.vision.feed_forward_length", 0), num("clip.vision.attention.head_count", 0), 0, 0, false); auto a = floats("v.patch_embd.weight", 768ull * E), b = floats("v.patch_embd.weight.1", 768ull * E); for (size_t i = 0; i < a.size(); i++) a[i] += b[i]; /* a still image fills both moments of a video pair */ patch = pack(a.data(), 768, E);
            first = vec("v.embedding_norm.weight", E); mn = vec("mm.input_norm.weight", E); mb = vec("mm.input_norm.bias", E); m0 = mat("mm.0", 4 * E, 4096, true); m2 = mat("mm.2", 4096, 2048, true); }
        if (word("clip.audio.projector_type") == "lfm3a") { can |= 2; const int E = num("clip.audio.embedding_length", 0); ear = tower("a.", num("clip.audio.block_count", 0), E, num("clip.audio.feed_forward_length", 0), num("clip.audio.attention.head_count", 0), 3, num("clip.audio.window_size", 32), false); mel = std::make_unique<Hearing>(); const int at[] = {0, 2, 3, 5, 6}; for (int i = 0; i < 5; i++) cb[i] = vec("a.conv1d." + std::to_string(at[i]) + ".bias", 256); for (int i = 0; i < 3; i++) cw[i] = flip("a.conv1d." + std::to_string(i ? i * 3 - 1 : 0) + ".weight", 9, 256); pw[0] = mat("a.conv1d.3", 256, 256, true); pw[1] = mat("a.conv1d.6", 256, 256, true);
            pre = mat("a.pre_encode.out", 4096, E, true); last = vec("a.post_ln.weight", E); an = vec("mm.a.mlp.0.weight", E); ab = vec("mm.a.mlp.0.bias", E); a1 = mat("mm.a.mlp.1", E, 2048, true); a3 = mat("mm.a.mlp.3", 2048, 2048, true); const size_t n = size_t((CHUNK * 8 + 16) / 2 + 8) * 64 * 256; F0 = take<float>(n); F1 = take<float>(n); }
        if (word("clip.gen.audio.projector_type") == "lfm3a_gen") { can |= 4; const int E = num("clip.gen.audio.embedding_length", 0); code = tower("a.gen.code.", num("clip.gen.audio.block_count", 0), E, num("clip.gen.audio.feed_forward_length", 0), num("clip.gen.audio.attention.head_count", 0), 1, 0, false); wave = tower("a.gen.wav.tfm.", 8, 512, 2304, 8, 7, 30, true);
            V = int(g.at("a.gen.code.embd.weight").dims[1]); codes_in = floats("a.gen.code.embd.weight", uint64_t(E) * V * CB); codes_out = floats("a.gen.code.out_embd.weight", 2048ull * V * CB); for (int i = 0; i < CB; i++) table[i] = pack(&codes_in[size_t(i) * V * E], E, V); from_state = mat("a.gen.code.proj_in", 2048, CB * E, true); hole = floats("a.gen.code.mask_embd", E); on = vec("a.gen.code.output_norm.weight", E); hn = vec("a.gen.code.head_norm.weight", uint64_t(E) * CB); H0 = take<float>(size_t(CB) * E);
            levels = floats("a.gen.wav.quant.first.codebook.weight", 4ull * (V - 1)); level = mat("a.gen.wav.quant.first.out_proj", 48, 256, true); into = mat("a.gen.wav.tfm.in_proj", 256, 512, true); wn = vec("a.gen.wav.tfm.output_norm.weight", 512); polar = mat("a.gen.wav.tfm.out_proj", 512, 1282, true);
            auto real = [&](const char* k, float d) { auto i = g.floats.find(k); return i == g.floats.end() ? d : float(i->second); }; temp0 = real("clip.gen.audio.sampling.temp", 0.4f); penalty = real("clip.gen.audio.sampling.penalty_repeat", 1.2f); top_k = num("clip.gen.audio.sampling.top_k", 0); last_n = num("clip.gen.audio.sampling.penalty_last_n", 64); }
        if (!can) throw std::runtime_error("no LFM3 image or sound network in this file"); room = std::max(can & 1 ? most * 4 : 0, can & 2 ? 4096 : 16); const size_t n = room + 32; int E = 0, FF = 0; for (auto* t : {&eye, &ear, &code, &wave}) { E = std::max(E, t->E); FF = std::max(FF, t->FF); } const size_t W = std::max({3 * E, 2048, FF});
        X = take<float>(n * E); Y = take<float>(n * std::max(E, 2048)); THREE = take<float>(n * W); Q = take<float>(n * E + 4096); G = take<float>(n * W); U = take<float>(n * W + 16384); KK = take<float>(n * E); VV = take<float>(n * E); CS = take<float>(n * 96); HG = take<float>(n * 32); pin = take<float>(std::max<size_t>(n * 2048, 1 << 18), true); q.wait_and_throw(); }
    void release() { for (void* p : owned) sycl::free(p, q); owned.clear(); }
    ~Media() { try { q.wait(); } catch (...) {} release(); }
};
template <class Fn> int guard(char* err, int n, Fn&& f) { try { f(); return 0; } catch (std::exception& x) { if (err && n > 0) snprintf(err, size_t(n), "%s", x.what()); return 1; } }
} // namespace

struct B4aVision { Media m; };
static B4aVision* open(const char* p, int most, char* err, int n) { B4aVision* r = nullptr; guard(err, n, [&] { r = new B4aVision{{p, most}}; }); return r; }
static void about(B4aVision* v, int* row, int* cell, int* extra, uint64_t* vram) { *row = 2048; *cell = 32; *extra = 0; *vram = v->m.bytes; }
static int encode(B4aVision* v, const uint8_t* rgb, int w, int h, float* out, char* err, int n) { return guard(err, n, [&] { v->m.see(rgb, w, h, out); }); }
static void close(B4aVision* v) { delete v; }
static int can(B4aVision* v) { return v->m.can; }
static int hear_rows(B4aVision*, int samples) { return Media::rows_of(samples); }
static int hear(B4aVision* v, const float* pcm, int samples, float* out, char* err, int n) { return guard(err, n, [&] { v->m.hear(pcm, samples, out); }); }
static int start(B4aVision* v, double t, unsigned seed, char* err, int n) { return guard(err, n, [&] { v->m.start(t, seed); }); }
static int step(B4aVision* v, const float* hidden, float* back, float* pcm, int* samples, int* over, char* err, int n) { return guard(err, n, [&] { *over = v->m.step(hidden, back, pcm, samples); }); }
static int sound(B4aVision* v, const int* c, float* pcm, int* samples, char* err, int n) { return guard(err, n, [&] { v->m.sound(c, pcm, samples); }); }
static int stop(B4aVision* v, float* pcm, int* samples, char* err, int n) { return guard(err, n, [&] { v->m.stop(pcm, samples); }); }
extern "C" B4A_EXPORT const B4aVisionModule* b4a_vision(void) { static const B4aVisionModule m = {B4A_VISION_VERSION, open, about, encode, close}; return &m; }
extern "C" B4A_EXPORT const B4aSoundModule* b4a_sound(void) { static const B4aSoundModule m = {B4A_SOUND_VERSION, can, hear_rows, hear, start, step, stop, sound}; return &m; }
