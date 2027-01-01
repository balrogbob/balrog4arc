// RotQuant: a cache at 1, 0.5 or 0.25 bit a number. One code holds a token's keys of all attending layers, a second one its values, after a rotation learned once for
// the model (serve/rotquant.py) that gathers nearly all of the energy in few numbers; those get the bits. As a code needs all layers, a token can only be packed when
// its pass is done: the newest tokens stay in an int8 window, and older ones are packed 32 at a time (encode). ask() reads the packed ones for one layer and leaves the
// largest score, the sum of the weights and the weighted values of every head, which attn_out joins with the window's (FarPart).
// A model with many attending layers has several codes, each for a few layers that follow each other (a Table and a Part each): a layer reads its whole code, so shorter ones are faster.
// Shapes: KVH key heads, HEADS that ask, so HEADS / KVH for each key head. The kernels always take 8 of them together, a unit; where there are fewer, the rest are zeros, and where there are more, a key head has several units.
// A model with sparse attention (kernels_qwen4.hpp) says which blocks of 4 tokens each question may see (sel); only packed blocks with one of those are read, so its time hardly grows with the context.
// That layers can share one code, and that attention can read it packed, is from arXiv 2612.40502, written here from the paper alone. A similar, earlier project is KVTC (arXiv 2511.01815), for stored caches.
#pragma once
#include "kernels_team.hpp"
#include <cmath>
#include <cstring>
#include <fstream>
#include <memory>

namespace b4a::rot {
constexpr int D = 256, BLOCK = 32; constexpr float GAIN_MOST = 3;
using dt = es::xmx::dpas_argument_type; using I64 = es::simd<int, 64>; using W16 = es::simd<uint32_t, 16>; constexpr auto any = es::properties{es::alignment<4>};
B4A_ESIMD I64 mul2(I64 a, W16 w, es::simd<uint32_t, 64> x) { return es::xmx::dpas<8, 8, int, int, uint32_t, int8_t, dt::u2, dt::s8>(a, w, es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
B4A_ESIMD I64 mul8(I64 a, es::simd<int8_t, 256> w, es::simd<int8_t, 256> x) { return es::xmx::dpas<8, 8, int, int, int8_t, int8_t>(a, w, x); }
template <int N> B4A_ESIMD es::simd<int8_t, N> to_bytes(es::simd<float, N> f) { es::simd<int, N> i = es::convert<int>(es::rnde<float, N>(f)); return es::convert<int8_t>(i); }

// One half of the table (keys or values) for one size: on the processor.
struct Half {
    int comps = 0, n2 = 0, n1 = 0, n = 0; std::vector<int> width, from; std::vector<float> step, bias, off, digits; std::vector<int> comp, shift;  // digits: [layer * row][n], what a digit of 1 adds to each number
    size_t bytes() const { return n2 / 4 + n1 / 8; }
};
struct Table {
    int layers = 0, rot = 0, heads = 0, row = 0; struct Raw { std::vector<float> dev, mean, P; } raw[2]; Half h[2];
    static std::vector<int> widths(const std::vector<float>& dev, double bits) {  // whole bits for each component, `bits` in all, where they lower the error most
        auto f = [&](double d) { std::vector<int> w(dev.size()); for (size_t i = 0; i < w.size(); i++) w[i] = int(std::clamp(std::nearbyint(.5 * (std::log2(std::max(double(dev[i]) * dev[i], 1e-30)) - d)), 0.0, 8.0)); return w; };
        double lo = -60, hi = 20; for (int i = 0; i < 60; i++) { const double d = (lo + hi) / 2; long s = 0; for (int x : f(d)) s += x; (s > bits ? lo : hi) = d; } return f(hi);
    }
    static float half_to_float(uint16_t v) { return float(sycl::bit_cast<half>(v)); }
    // A file holds one table or several, one after the other: for the first layers, the next ones and so on.
    static std::vector<Table> open(const std::string& path) { std::ifstream f(path, std::ios::binary); std::vector<Table> v; do v.emplace_back(f, path); while (f.peek() != std::char_traits<char>::eof()); return v; }
    Table(std::istream& f, const std::string& path) {
        char m[4]; int head[4]; if (!f.read(m, 4) || std::memcmp(m, "RQT1", 4) || !f.read(reinterpret_cast<char*>(head), 16)) throw std::runtime_error("no RotQuant table: " + path);
        layers = head[0]; heads = head[1]; rot = head[3]; row = heads * D; if (heads < 1 || heads > 16 || head[2] != D || layers < 1 || layers > 256) throw std::runtime_error("this RotQuant table is for another kind of model");
        for (int s = 0; s < 2; s++) { int c = 0; if (!f.read(reinterpret_cast<char*>(&c), 4) || c < 1 || c > layers * row) throw std::runtime_error("damaged RotQuant table"); Raw& r = raw[s]; const size_t R = size_t(layers) * row; r.dev.resize(c); r.mean.resize(R); std::vector<uint16_t> p(R * c);
            f.read(reinterpret_cast<char*>(r.dev.data()), c * 4); f.read(reinterpret_cast<char*>(r.mean.data()), R * 4); if (!f.read(reinterpret_cast<char*>(p.data()), p.size() * 2)) throw std::runtime_error("damaged RotQuant table"); r.P.resize(p.size()); for (size_t i = 0; i < p.size(); i++) r.P[i] = half_to_float(p[i]);
            }
    }
    // bits a number on average. The keys get 62% of them: with half, the model finds the wrong place in the text long before the values are too coarse. B4A_ROT_KEYS: another share, for tests.
    void set(double bits, double keys = .62) { static const double asked = [] { const char* e = std::getenv("B4A_ROT_KEYS"); return e ? std::clamp(std::atof(e), .1, .9) : 0.0; }(); static const double size = [] { const char* e = std::getenv("B4A_ROT_BITS"); return e ? std::clamp(std::atof(e), .1, 1.) : 0.0; }(); if (asked) keys = asked; if (size) bits = size;  /* both for tests */ for (int k = 0; k < 2; k++) h[k] = Half(), build(h[k], raw[k], bits * double(size_t(layers) * row) * 2 * (k ? 1 - keys : keys)); }
    void build(Half& o, const Raw& r, double bits) {
        static const float STEP[9] = {0, 1.596f, .9957f, .586f, .3352f, .1881f, .1041f, .0569f, .0308f}; const auto w = widths(r.dev, bits); const size_t R = size_t(layers) * row, C = r.dev.size();
        for (size_t c = 0; c < C; c++) if (w[c]) { o.from.push_back(int(c)); o.width.push_back(w[c]); o.step.push_back(STEP[w[c]] * r.dev[c]); } o.comps = int(o.from.size());
        for (int c = 0; c < o.comps; c++) for (int k = 0; k < o.width[c] / 2; k++) o.comp.push_back(c), o.shift.push_back(2 * k); o.n2 = (int(o.comp.size()) + 31) / 32 * 32; o.comp.resize(o.n2, -1); o.shift.resize(o.n2, 0);
        for (int c = 0; c < o.comps; c++) if (o.width[c] % 2) o.comp.push_back(c), o.shift.push_back(o.width[c] - 1); o.n1 = (int(o.comp.size()) - o.n2 + 63) / 64 * 64; o.n = o.n2 + o.n1; o.comp.resize(o.n, -1); o.shift.resize(o.n, 0); if (o.n > 4096) throw std::runtime_error("too many digits in the RotQuant table");
        o.bias.assign(o.comps, 0); o.off = r.mean; o.digits.assign(R * o.n, 0); std::vector<double> b(o.comps);
        for (size_t d = 0; d < R; d++) { const float* p = &r.P[d * C]; double add = 0; for (int c = 0; c < o.comps; c++) { b[c] -= double(p[o.from[c]]) * r.mean[d]; add += double(p[o.from[c]]) * o.step[c] * (.5 - half_of(o, c)); } o.off[d] += float(add); for (int i = 0; i < o.n; i++) if (o.comp[i] >= 0) o.digits[d * o.n + i] = p[o.from[o.comp[i]]] * o.step[o.comp[i]] * float(1 << o.shift[i]); }
        for (int c = 0; c < o.comps; c++) o.bias[c] = float(b[c] / o.step[c] + half_of(o, c));
    }
    static double half_of(const Half& o, int c) { return double(1 << (o.width[c] - 1)); }
};

// Everything on the card: tables, codes and scratch. rows: the most tokens that can be packed; most: how many tokens may ask at once.
// What the codes of all layers share: only one of them is packed or asked at a time. Each Part says what it needs (need), then the memory is taken once.
struct Scratch {
    size_t n[16]{}; void* p[16]{}; uint64_t total = 0;
    void need(int i, size_t bytes) { n[i] = std::max(n[i], bytes); }
    void take(sycl::queue& q) { for (int i = 0; i < 16; i++) if (n[i]) { p[i] = sycl::malloc_device(n[i], q); if (!p[i]) throw std::runtime_error("no video memory left for RotQuant"); total += n[i]; } }
    void drop(sycl::queue& q) { for (void*& x : p) if (x) sycl::free(x, q), x = nullptr; }
};
template <int KVH, int HEADS> class Part {
    static constexpr int ROW = KVH * D, PER = HEADS / KVH, GROUPS = (PER + 7) / 8, UN = KVH * GROUPS, H = UN * 8; static_assert(UN % 2 == 0 && HEADS % KVH == 0);  // UN: units, each 8 rows of scores in the scratch (H in all) for one key head
    struct Side { int comps, n2, n1, n; float *turn, *bias, *off, *mid, *mean; int *top, *comp, *shift, *digit; int8_t* table; float *cs, *rs; uint32_t* code; half* length; size_t words; } s[2]{};
    sycl::queue& q; std::vector<void*> mine; int L, rows, most, vspan, vspans, groups16[2]; float *gs, *go, *gf, *part, *sums, *wsc, *Zp, *X, *best; int8_t *gi, *wb; uint8_t* C; int* n_dev; uint64_t total = 0; int scales; float *steps, *dots;
    template <class T> T* dev(size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("no video memory left for RotQuant"); mine.push_back(p); total += n * sizeof(T); return p; }
    template <class T> T* send(const std::vector<T>& v) { T* p = dev<T>(v.size()); q.memcpy(p, v.data(), v.size() * sizeof(T)).wait(); return p; }
    static constexpr int LOT = 8;  // blocks packed at a time
public:
    float *top, *sum, *val; int packed = 0;  // what ask() leaves: [token * HEADS + head], and D values each
    uint64_t bytes() const { return total; } int at_once() const { return most; } size_t per_token() const { return (s[0].words / 8 + s[1].words / BLOCK) * 4 + size_t(L) * 4; }
    static int at_once(int rows, int most) { return std::max(most, int(std::min<size_t>(32, (size_t(256) << 20) / (size_t(rows / BLOCK) * 164 * H)) / 8 * 8)); }  // prompts ask for up to 32 tokens at once where the scratch stays under 256 MiB
    Part(sycl::queue& q_, const Table& t, int rows_, int most_, Scratch& w) : q(q_), L(t.layers), rows((rows_ + BLOCK - 1) / BLOCK * BLOCK), most(at_once(rows, most_)) {
        if (t.heads != KVH) throw std::runtime_error("this RotQuant table is for another kind of model");
        vspan = std::max(256, (rows / 64 + 31) / 32 * 32); vspans = (rows + vspan - 1) / vspan; const size_t R = size_t(L) * ROW; std::vector<std::vector<int8_t>> tab(2); std::vector<std::vector<float>> cs(2), rs(2);
        for (int k = 0; k < 2; k++) { const Half& o = t.h[k]; const auto& raw = t.raw[k]; Side& x = s[k]; const int n = o.n, G = (o.comps + 15) / 16; const size_t C0 = raw.dev.size(); x.comps = o.comps; x.n2 = o.n2; x.n1 = o.n1; x.n = n; groups16[k] = G;
            std::vector<float> turn(size_t(G) * R * 16, 0.0f), bias(G * 16, 0.0f); std::vector<int> top_(G * 16, 0); for (int c = 0; c < o.comps; c++) { bias[c] = o.bias[c]; top_[c] = (1 << o.width[c]) - 1; for (size_t d = 0; d < R; d++) turn[(size_t(c / 16) * R + d) * 16 + c % 16] = raw.P[d * C0 + o.from[c]] / o.step[c]; }
            x.turn = send(turn); x.bias = send(bias); x.top = send(top_); x.comp = send(o.comp); x.shift = send(o.shift);  tab[k].assign(R * n, 0); cs[k].assign(size_t(L) * KVH * n, 1.0f); rs[k].assign(R, 1.0f); std::vector<float> off = o.off; if (k == 1) for (size_t d = 0; d < R; d++) for (int c = 0; c < n; c++) off[d] += o.digits[d * n + c] * (c < o.n2 ? 1.5f : 0.5f);
            for (int a = 0; a < L * KVH; a++) { const float* m = &o.digits[size_t(a) * D * n]; float* cc = &cs[k][size_t(a) * n]; int8_t* to = &tab[k][size_t(a) * D * n];
                if (k == 0) for (int c = 0; c < n; c++) { float b = 0; for (int d = 0; d < D; d++) b = std::max(b, std::fabs(m[size_t(d) * n + c])); cc[c] = b = b > 0 ? b / 127 : 1; for (int d = 0; d < D; d++) to[size_t(c / 8) * 2048 + d / 32 * 256 + d % 32 / 4 * 32 + c % 8 * 4 + d % 4] = int8_t(std::rint(m[size_t(d) * n + c] / b)); }
                else { for (int c = 0; c < n; c++) { double b = 0; for (int d = 0; d < D; d++) b += double(m[size_t(d) * n + c]) * m[size_t(d) * n + c]; cc[c] = b > 0 ? float(std::sqrt(b / D)) : 0; }
                    for (int d = 0; d < D; d++) { float b = 0; for (int c = 0; c < n; c++) if (cc[c] > 0) b = std::max(b, std::fabs(m[size_t(d) * n + c] / cc[c])); b = b > 0 ? b / 127 : 1; rs[k][size_t(a) * D + d] = b; for (int c = 0; c < n; c++) to[size_t(d / 8) * n * 8 + c / 32 * 256 + c % 32 / 4 * 32 + d % 8 * 4 + c % 4] = cc[c] > 0 ? int8_t(std::rint(m[size_t(d) * n + c] / cc[c] / b)) : int8_t(0); } } }
            x.off = send(off); x.table = send(tab[k]); std::vector<float> mid(G * 32, 0.0f); std::vector<int> digit(G * 32, 0);  // for unpacking: [middle of the code, step squared], and [first digit of 2 bits, digit of 1 bit or -1]
            for (int c = 0, two = 0, one = o.n2; c < o.comps; c++) { mid[c * 2] = float(1 << (o.width[c] - 1)) - 0.5f; mid[c * 2 + 1] = o.step[c] * o.step[c]; digit[c * 2] = two; two += o.width[c] / 2; digit[c * 2 + 1] = o.width[c] % 2 ? one++ : -1; } x.mid = send(mid); x.digit = send(digit); x.mean = send(raw.mean); x.cs = send(cs[k]); x.rs = send(rs[k]); x.words = k == 0 ? o.bytes() / 4 * 8 : o.bytes() / 4 * BLOCK; x.code = dev<uint32_t>(x.words * (k == 0 ? rows / 8 : rows / BLOCK)); x.length = dev<half>(size_t(L) * rows); }
        const size_t M = most, B = rows / BLOCK, MV = 4 * size_t(vspans) + 2 * M, F = 4; scales = (s[0].n2 / 32 + 3) / 4 + (s[0].n1 / 32 + 3) / 4;
        const size_t want[16] = {M * H * scales * F, M * H * F, M * (s[0].n / 32) * UN * 256, M * (s[0].n / 32) * UN * 256 * F, M * B * H * 32 * F, M * H * F, MV * 4 * UN * 16 * F, M * B * H * F, M * B * H * 32, MV * UN * 128 * (s[1].n / 16) * F,
            M * HEADS * F, M * HEADS * F, M * HEADS * D * F, size_t(LOT) * R * BLOCK * F, size_t(LOT) * groups16[0] * L * (512 + BLOCK) * F, size_t(LOT) * std::max(groups16[0], groups16[1]) * 16 * BLOCK}; for (int i = 0; i < 16; i++) w.need(i, want[i]);
        n_dev = dev<int>(1); q.fill(n_dev, 0, 1).wait();
    }
    void take(const Scratch& w) {
        int i = 0; auto next = [&]<class T>(T*& p) { p = static_cast<T*>(w.p[i++]); }; next(gs); next(go); next(gi); next(gf); next(part); next(best); next(sums); next(wsc); next(wb); next(Zp); next(top); next(sum); next(val); next(X); next(steps); next(C); dots = steps + size_t(LOT) * groups16[0] * L * 512; }
    ~Part() { q.wait(); for (void* p : mine) sycl::free(p, q); } Part(const Part&) = delete;
    void use(int n) { packed = n; q.fill(n_dev, n / BLOCK, 1); }  // n: a multiple of 32. Fewer than before goes back to that point
    // Packs `count` tokens (a multiple of 32) that lie in the rows at[0], at[1], ... of all attending layers' int8 rows, behind those packed so far. at: readable by the card until the queue is done.
    void encode(const std::vector<KvHalf>& keys, const std::vector<KvHalf>& values, const int* at, int count) {
        if (count % BLOCK || packed + count > rows) throw std::logic_error("RotQuant: a wrong number of rows");
        for (int done = 0; done < count; done += LOT * BLOCK) { const int B = std::min(LOT, (count - done) / BLOCK); for (int k = 0; k < 2; k++) lot(s[k], groups16[k], k, k ? values : keys, at + done, packed + done, B); } use(packed + count);
    }
    // Unpacks `count` tokens from token `at` on (both multiples of 32) into the int8 rows row[0], row[1], ...
    void decode(const std::vector<KvHalf>& keys, const std::vector<KvHalf>& values, int at, int count, const int* row) {
        if (at % BLOCK || count % BLOCK || at + count > packed) throw std::logic_error("RotQuant: a wrong part to unpack");
        for (int done = 0; done < count; done += LOT * BLOCK) { const int B = std::min(LOT, (count - done) / BLOCK); for (int k = 0; k < 2; k++) unpack(s[k], groups16[k], k, k ? values : keys, at + done, row + done, B); }
    }
    // f(pointer, bytes) for all that n packed tokens consist of (n: a multiple of 32): for checkpoints and saved conversations.
    template <class Fn> void raw(int n, Fn&& f) { for (int k = 0; k < 2; k++) { if (n) f(s[k].code, s[k].words * 4 * (k == 0 ? n / 8 : n / BLOCK)); for (int l = 0; l < L && n; l++) f(s[k].length + size_t(l) * rows, size_t(n) * 2); } }
    size_t raw_bytes(int n) const { return n ? s[0].words * 4 * (n / 8) + s[1].words * 4 * (n / BLOCK) + size_t(L) * n * 4 : 0; }
private:
    void unpack(const Side& x, int G, int k, const std::vector<KvHalf>& all, int at, const int* row, int B) {
        uint8_t* C_ = C; const size_t words = x.words, R = size_t(L) * ROW; const int *dg = x.digit, *top_ = x.top; const int n2 = x.n2, comps = x.comps, rows_ = rows; const uint32_t* code = x.code + size_t(k == 0 ? at / 8 : at / BLOCK) * words;
        q.parallel_for(sycl::range<1>(size_t(B) * comps * BLOCK), [=](sycl::id<1> id) { const int t = int(id[0] % BLOCK), c = int(id[0] / BLOCK % comps), b = int(id[0] / BLOCK / comps);
            auto digit = [&](int g) { const bool two = g < n2; const int i = two ? g : g - n2; size_t w; int sh;
                if (k == 0) { const int j = two ? i : i / 64 * 32 + i % 32; w = size_t(b * 4 + t / 8) * words + (two ? 0 : n2 / 2) + j / 16 * 8 + t % 8; sh = j % 16 / 4 * 8 + j % 4 * 2 + (two ? 0 : i / 32 % 2); }
                else { w = size_t(b) * words + (two ? i / 8 * 16 : n2 * 2 + i / 16 * 16) + t / 16 * 8 + i % 8; sh = t % 16 / 4 * 8 + t % 4 * 2 + (two ? 0 : i / 8 % 2); } return code[w] >> sh & (two ? 3u : 1u); };
            uint32_t v = 0; int bits = 0; for (int m = top_[c]; m; m >>= 1) bits++; for (int i = 0; i < bits / 2; i++) v |= digit(dg[c * 2] + i) << (2 * i); if (dg[c * 2 + 1] >= 0) v |= digit(dg[c * 2 + 1]) << (bits - 1); C_[(size_t(b) * G * 16 + c) * 32 + t] = uint8_t(v); });
        const float *turn = x.turn, *mid = x.mid, *mean = x.mean;
        for (int l = 0; l < L; l++) { const KvHalf h = all[l]; const half* len = x.length + size_t(l) * rows_ + at;
            q.parallel_for(sycl::nd_range<1>(size_t(B) * BLOCK * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int g = int(it.get_group_linear_id()), kh = g % KVH, p = g / KVH, t = p % BLOCK, b = p / BLOCK, ln = int(sg.get_local_linear_id()); const size_t d0 = size_t(l) * ROW + kh * D; float v[D / 16];
                _Pragma("unroll") for (int j = 0; j < D / 16; j++) v[j] = mean[d0 + j * 16 + ln];
                for (int c = 0; c < comps; c++) { const float z = (float(C_[(size_t(b) * G * 16 + c) * 32 + t]) - mid[c * 2]) * mid[c * 2 + 1]; const float* e = turn + (size_t(c / 16) * R + d0) * 16 + c % 16; _Pragma("unroll") for (int j = 0; j < D / 16; j++) v[j] += z * e[size_t(j * 16 + ln) * 16]; }
                const float m = float(len[p]); _Pragma("unroll") for (int j = 0; j < D / 16; j++) v[j] *= m; store_int8(sg, ln, v, h.row<KvQ::Int8, KVH>(row[p], kh), h.scale<KvQ::Int8, KVH>(row[p], kh)); }); }
    }
    // The rows of B * 32 tokens to length 1 (their lengths go to `length`), turned so that 32 tokens lie next to each other: X.
    void spread(const std::vector<KvHalf>& all, const int* from, half* length, int B) {
        float* X_ = X; const size_t R = size_t(L) * ROW; const int rows_ = rows;
        for (int l = 0; l < L; l++) { const KvHalf h = all[l]; half* len = length ? length + size_t(l) * rows_ : nullptr;  // to length 1, turned so that 32 tokens lie next to each other
            q.parallel_for(sycl::nd_range<1>(size_t(B) * BLOCK * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int t = int(it.get_group_linear_id()), ln = int(sg.get_local_linear_id()); float e = 0; auto value = [&](int j) { const int d = j * 16 + ln, kh = d / D, i = d % D; return float(h.row<KvQ::Int8, KVH>(from[t], kh)[i]) * float(h.scale<KvQ::Int8, KVH>(from[t], kh)[i / 64]); };
                for (int j = 0; j < ROW / 16; j++) { const float v = value(j); e += v * v; }
                const half m = half(sycl::fmax(sycl::sqrt(sycl::reduce_over_group(sg, e, sycl::plus<float>()) * (1.0f / ROW)), 1e-6f)); const float inv = 1.0f / float(m); if (ln == 0 && len) len[t] = m;
                float* to = X_ + size_t(t / BLOCK) * R * BLOCK + (size_t(l) * ROW) * BLOCK + t % BLOCK; for (int j = 0; j < ROW / 16; j++) to[size_t(j * 16 + ln) * BLOCK] = value(j) * inv; }); }
    }
    void lot(const Side& x, int G, int k, const std::vector<KvHalf>& all, const int* from, int at, int B) {
        const float* X_ = X; uint8_t* C_ = C; const size_t R = size_t(L) * ROW; spread(all, from, x.length + at, B);
        const float *turn = x.turn, *bias = x.bias, *mid = x.mid; const int* most_ = x.top; const int L_ = L; const bool even = k == 0; float *cum = steps, *dot = dots;
        launch_esimd<1, 64>(q, size_t(B) * G, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), g = id % G, b = id / G; es::simd<float, 512> a; es::simd<float, 16> bs = es::block_load<float, 16>(bias + g * 16, any); es::simd<int, 16> tp = es::block_load<int, 16>(most_ + g * 16, any);
#pragma unroll
            for (int c = 0; c < 16; c++) a.template select<32, 1>(c * 32) = float(bs[c]);
            const float *E = turn + size_t(g) * R * 16, *Y = X_ + size_t(b) * R * BLOCK;
            for (int d = 0; d < int(R); d++) { es::simd<float, 16> e = es::block_load<float, 16>(E + size_t(d) * 16, any); es::simd<float, 32> y = es::block_load<float, 32>(Y + size_t(d) * 32, any);
#pragma unroll
                for (int c = 0; c < 16; c++) a.template select<32, 1>(c * 32) += y * float(e[c]);
                if (even && d % ROW == ROW - 1) { float* to = cum + (size_t(id) * L_ + d / ROW) * 512;
#pragma unroll
                    for (int i = 0; i < 8; i++) es::block_store<float, 64>(to + i * 64, a.template select<64, 1>(i * 64), any); } }
            const es::simd<float, 32> md = es::block_load<float, 32>(mid + g * 32, any);
#pragma unroll
            for (int c = 0; c < 16; c++) { es::simd<float, 32> f = es::rndd<float, 32>(es::simd<float, 32>(a.template select<32, 1>(c * 32))); f = es::max(f, 0.0f); f = es::min(f, float(int(tp[c]))); es::simd<int, 32> i = es::convert<int>(f); es::simd<uint8_t, 32> o = es::convert<uint8_t>(i); es::block_store<uint8_t, 32>(C_ + (size_t(b) * G * 16 + g * 16 + c) * 32, o, any); a.template select<32, 1>(c * 32) = (f - float(md[c * 2])) * float(md[c * 2 + 1]); }
            if (even) for (int l = 0; l < L_; l++) { es::simd<float, 32> o = 0.0f; const float* now = cum + (size_t(id) * L_ + l) * 512;  // these digits' part of the product of each layer's keys with what the code makes of them
#pragma unroll
                for (int c = 0; c < 16; c++) { es::simd<float, 32> p = es::block_load<float, 32>(now + c * 32, any); if (l) p -= es::block_load<float, 32>(now - 512 + c * 32, any); else p -= float(bs[c]); o += p * a.template select<32, 1>(c * 32); }
                es::block_store<float, 32>(dot + (size_t(id) * L_ + l) * BLOCK, o, any); } });
        // Rounding makes keys shorter, by a tenth at 1 bit and a third at a quarter. A token that is right for a question would then lose against the newest ones in the int8 window, or against one that was
        // rounded less. So each layer's keys get the length at which their product with the true ones is right. The idea is that of RaBitQ's unbiased estimate (arXiv 2405.12497).
        if (even) { const float* mean = x.mean; half* len = x.length; const int rows_ = rows;
            launch_esimd<1, 64>(q, size_t(B) * L, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const int id = int(it.get_global_linear_id()), l = id % L_, b = id / L_; es::simd<float, 32> e = 0.0f, p = 0.0f; const float* Y = X_ + (size_t(b) * R + size_t(l) * ROW) * BLOCK;
                for (int d = 0; d < ROW; d += 16) { es::simd<float, 16> m = es::block_load<float, 16>(mean + size_t(l) * ROW + d, any);
#pragma unroll
                    for (int i = 0; i < 16; i++) { es::simd<float, 32> y = es::block_load<float, 32>(Y + size_t(d + i) * 32, any); e += y * y; p += y * float(m[i]); } }
                for (int g = 0; g < G; g++) p += es::block_load<float, 32>(dot + ((size_t(b) * G + g) * L_ + l) * BLOCK, any);
                es::simd<float, 32> by = e / es::max(p, 1e-3f); by = es::max(es::min(by, GAIN_MOST), 0.5f); half* at_ = len + size_t(l) * rows_ + at + b * BLOCK; es::simd<uint32_t, 16> w = ld<16>(reinterpret_cast<const uint32_t*>(at_)); es::simd<half, 32> h = w.template bit_cast_view<half>(); es::simd<float, 32> n = es::convert<float>(h); n *= by; h = es::convert<half>(n);
                es::block_store<uint32_t, 16>(reinterpret_cast<uint32_t*>(at_), h.template bit_cast_view<uint32_t>(), any); }); }
        const int *comp = x.comp, *shift = x.shift; const int n2 = x.n2; const size_t words = x.words; auto digit = [=](int b, int i, int t) { const int c = comp[i]; return c < 0 ? 0u : uint32_t(C_[(size_t(b) * G * 16 + c) * 32 + t]) >> shift[i]; };
        if (k == 0) { uint32_t* to = x.code + size_t(at / 8) * words;  // [8 tokens][16 digits of 2 bits, or 32 of 1 bit][token]
            q.parallel_for(sycl::range<1>(size_t(B) * 4 * words), [=](sycl::id<1> id) { const size_t w = id[0] % words; const int o = int(id[0] / words), t = o % 4 * 8 + int(w % 8), g = int(w / 8); uint32_t v = 0;
                if (g < n2 / 16) for (int i = 0; i < 16; i++) v |= (digit(o / 4, g * 16 + i, t) & 3) << (i / 4 * 8 + i % 4 * 2); else { const int p = g - n2 / 16, base = n2 + p / 2 * 64 + p % 2 * 16; for (int i = 0; i < 16; i++) v |= ((digit(o / 4, base + i, t) & 1) | (digit(o / 4, base + 32 + i, t) & 1) << 1) << (i / 4 * 8 + i % 4 * 2); } to[id[0]] = v; }); }
        else { uint32_t* to = x.code + size_t(at / BLOCK) * words;  // [block][8 digits of 2 bits, or 16 of 1 bit][16 tokens][digit]
            q.parallel_for(sycl::range<1>(size_t(B) * words), [=](sycl::id<1> id) { const size_t w = id[0] % words; const int b = int(id[0] / words), g = int(w / 16), half_ = int(w / 8 % 2), lane = int(w % 8); uint32_t v = 0; const bool two = g < n2 / 8; const int i = two ? g * 8 + lane : n2 + (g - n2 / 8) * 16 + lane;
                for (int t = 0; t < 16; t++) v |= (two ? digit(b, i, half_ * 16 + t) & 3 : (digit(b, i, half_ * 16 + t) & 1) | (digit(b, i + 8, half_ * 16 + t) & 1) << 1) << (t / 4 * 8 + t % 4 * 2); to[id[0]] = v; }); }
    }
public:
    // Layer l (counted among the attending ones) asks for T tokens: qv, qs as attn_prepare leaves them for an int8 cache. Can be recorded: how many tokens are packed is read when it runs.
    // sel: null, or which blocks of 4 tokens token t of these may see, bit by bit: sel[128 tokens][stride], its own word at t. The bits must stand when it runs.
    void ask(int l, const int8_t* qv, const float* qs, int T, const uint32_t* sel = nullptr, int stride = 0) {
        const Side &K = s[0], &V = s[1]; const int Kn = K.n, Vn = V.n, kd = K.n / 32, n2 = K.n2, v32 = V.n2 / 32, k2 = K.n2 / 32, k1 = K.n1 / 64, k2g = (k2 + 3) / 4, sn = scales, v2 = V.n2 / 16, vs = V.n / 16, more = (T + 3) / 4, vb = vspan / BLOCK * more, vsp = (rows / BLOCK + vb - 1) / vb, cap = rows / BLOCK, span = std::max(1, (cap + 1023) / 1024) * more, spans = (cap + span - 1) / span; const size_t kw = K.words, vw = V.words;
        const int8_t *kt = K.table + size_t(l) * ROW * Kn, *vt = V.table + size_t(l) * ROW * Vn; const float *kcs = K.cs + size_t(l) * KVH * Kn, *vcs = V.cs + size_t(l) * KVH * Vn, *vrs = V.rs + size_t(l) * ROW, *kof = K.off + size_t(l) * ROW, *vof = V.off + size_t(l) * ROW; const half *kl = K.length + size_t(l) * rows, *vl = V.length + size_t(l) * rows;
        const uint32_t *kcode = K.code, *vcode = V.code; const int* used = n_dev; float *gs = this->gs, *go = this->go, *gf = this->gf, *part = this->part, *sums = this->sums, *wsc = this->wsc, *Zp = this->Zp, *best = this->best, *Top = top, *Sum = sum, *Val = val; int8_t *gi = this->gi, *wb = this->wb; constexpr float none = -std::numeric_limits<float>::max();
        launch_esimd<64, 16384>(q, size_t(T) * UN, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // the questions in the code's terms
            es::slm_init<16384>(); const int gr = int(it.get_group_linear_id()), tk = gr / UN, un = gr % UN, kh = un / GROUPS, low = un % GROUPS * 8, id = int(it.get_local_linear_id()); constexpr int BIG = 8192, SC = 4096, OF = 4160, REST = 6144;
            if (id < 8 && low + id < PER) { const size_t row = size_t(tk) * HEADS + kh * PER + low + id; es::simd<uint32_t, 64> w = ld<64>(qv + row * D); es::simd<int8_t, 256> b = w.template bit_cast_view<int8_t>(); es::simd<float, 4> a = es::block_load<float, 4>(qs + row * 4, any); es::simd<float, 256> v = es::convert<float>(b);
#pragma unroll
                for (int g = 0; g < 4; g++) v.template select<64, 1>(g * 64) *= float(a[g]) * (1.0f / 16.0f);
                es::simd<float, 256> f = v * es::block_load<float, 256>(kof + kh * D, any); const float m = es::hmax<float>(es::simd<float, 256>(es::abs(v))) * (1.0f / 127.0f); es::slm_block_store<float, 1>(OF + id * 4, es::simd<float, 1>(es::reduce<float>(f, std::plus<>()))); es::slm_block_store<float, 1>(SC + id * 4, es::simd<float, 1>(m));
                es::simd<int8_t, 256> r = to_bytes<256>(v * (m > 0 ? 1.0f / m : 0.0f)); es::simd<uint32_t, 64> ri = r.template bit_cast_view<uint32_t>();
#pragma unroll
                for (int k = 0; k < 8; k++) es::slm_block_store<uint32_t, 8>(k * 256 + id * 32, ri.template select<8, 1>(k * 8)); }
            else if (id < 8) { es::slm_block_store<float, 1>(OF + id * 4, es::simd<float, 1>(0.0f)); es::slm_block_store<float, 1>(SC + id * 4, es::simd<float, 1>(0.0f));
#pragma unroll
                for (int k = 0; k < 8; k++) es::slm_block_store<uint32_t, 8>(k * 256 + id * 32, es::simd<uint32_t, 8>(0u)); }
            es::barrier(); const F8 sc = es::slm_block_load<float, 8>(SC); F8 of = es::slm_block_load<float, 8>(OF);
            for (int u = 0; u < 2; u++) { const int cb = id + u * 64; if (cb >= kd) break; F8 big = 0.0f;
#pragma unroll
                for (int g4 = 0; g4 < 4; g4++) { I64 S = 0; const int8_t* w = kt + size_t(kh) * D * Kn + size_t(cb * 4 + g4) * 2048;
#pragma unroll
                    for (int k = 0; k < 8; k++) { es::simd<int8_t, 256> t = es::block_load<int8_t, 256>(w + k * 256, any); es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(k * 256); S = mul8(S, t, es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
                    es::simd<float, 64> f = es::convert<float>(S); F8 cs = es::block_load<float, 8>(kcs + size_t(kh) * Kn + cb * 32 + g4 * 8, any);
#pragma unroll
                    for (int h = 0; h < 8; h++) { F8 r = f.template select<8, 1>(h * 8) * cs * float(sc[h]); es::block_store<float, 8>(gf + (size_t(tk) * kd + cb) * (UN * 256) + un * 256 + h * 32 + g4 * 8, r, any); big[h] = std::max(float(big[h]), es::hmax<float>(F8(es::abs(r)))); } } es::slm_block_store<float, 8>(BIG + cb * 32, big); }
            es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::group>(); es::barrier(); F8 rest = 0.0f;
            for (int u = 0; u < 2; u++) { const int cb = id + u * 64; if (cb >= kd) break; es::simd<int8_t, 256> o; const int lo = cb < k2 ? 0 : k2, first = lo + (cb - lo) / 4 * 4, last = std::min(first + 4, cb < k2 ? k2 : kd); F8 m8 = 0.0f; for (int t = first; t < last; t++) m8 = es::max(m8, es::slm_block_load<float, 8>(BIG + t * 32));
                m8 *= 1.0f / 127.0f; if (cb == first) es::block_store<float, 8>(gs + (size_t(tk) * sn + (cb < k2 ? cb / 4 : k2g + (cb - k2) / 4)) * H + un * 8, m8, any);
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<float, 32> g = es::block_load<float, 32>(gf + (size_t(tk) * kd + cb) * (UN * 256) + un * 256 + h * 32, any); es::simd<int8_t, 32> r = to_bytes<32>(g * (m8[h] > 0 ? 1.0f / float(m8[h]) : 0.0f)); o.template select<32, 1>(h * 32) = r; es::simd<float, 32> f = es::convert<float>(r); f = g - f * float(m8[h]); rest[h] += es::reduce<float>(f, std::plus<>()) * (cb * 32 < n2 ? 1.5f : 0.5f); }
                es::block_store<int8_t, 256>(gi + (size_t(tk) * kd + cb) * (UN * 256) + un * 256, o, any); }
            es::slm_block_store<float, 8>(REST + id * 32, rest); es::barrier(); if (id == 0) { for (int t = 0; t < 64; t++) of += es::slm_block_load<float, 8>(REST + t * 32); es::block_store<float, 8>(go + tk * H + un * 8, of, any); F8 lo = none; es::block_store<float, 8>(best + tk * H + un * 8, lo, any); } });
        const int runs = (spans + 63) / 64;
        launch_esimd<64, 65536>(q, size_t(T) * runs * (UN / 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // the scores of all packed tokens, and each head's largest
            es::slm_init<65536>(); const int all = int(it.get_group_linear_id()), kp = all % (UN / 2), gr = all / (UN / 2), tk = gr / runs, lid = int(it.get_local_linear_id()), s_ = lid * runs + gr % runs; const int8_t* g = gi + size_t(tk) * kd * (UN * 256) + kp * 512; /* a group takes two units */ const int blocks = es::block_load<int, 1>(used, any)[0]; if (gr % runs >= blocks) return;  // each thread takes every (runs * 64)th block, so that few tokens keep the whole card busy too
            for (int j = lid; j < kd; j += 64) { es::slm_block_store<uint32_t, 64>(j * 512, ld<64>(g + size_t(j) * (UN * 256))); es::slm_block_store<uint32_t, 64>(j * 512 + 256, ld<64>(g + size_t(j) * (UN * 256) + 256)); } es::barrier();
            const float* scale = gs + size_t(tk) * sn * H; const es::simd<float, 16> of = es::block_load<float, 16>(go + tk * H + kp * 16, any); es::simd<float, 16> hi = none;
            for (int b = s_; b < blocks; b += runs * 64) { uint32_t seen = 255; if (sel) { const uint32_t word = es::block_load<uint32_t, 1>(sel + size_t(b / 4) * stride + tk, any)[0]; seen = word >> (b % 4 * 8) & 255u; } if (!seen) continue;
                for (int o = 0; o < 4; o++) { const int e = o / 2, kh = o % 2, sl = kh * 256; I64 S0 = 0, S1 = 0; es::simd<float, 64> F0 = 0.0f, F1 = 0.0f; const uint32_t* code = kcode + (size_t(b) * 4 + e * 2) * kw;  // 8 heads and 16 tokens at a time: with 16 heads the registers run out
                    auto add = [&](int g) SYCL_ESIMD_FUNCTION { const F8 sc = es::block_load<float, 8>(scale + g * H + kp * 16 + kh * 8, any); es::simd<float, 64> x;  // 128 digits are summed: into scores, at their own scale
#pragma unroll
                        for (int h = 0; h < 8; h++) x.template select<8, 1>(h * 8) = float(sc[h]);
                        F0 += es::convert<float>(S0) * x; F1 += es::convert<float>(S1) * x; S0 = 0; S1 = 0; };
                    for (int j = 0; j < k2; j++) { W16 a = ld<16>(code + j * 16), c = ld<16>(code + kw + j * 16); es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(j * 512 + sl); S0 = mul2(S0, a, x); S1 = mul2(S1, c, x); if (j % 4 == 3 || j == k2 - 1) add(j / 4); }
                    for (int j = 0; j < k1; j++) { const uint32_t* w = code + (k2 + j) * 16; W16 a = ld<16>(w), c = ld<16>(w + kw); const int at = (k2 + 2 * j) * 512 + sl;
                        es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(at); S0 = mul2(S0, W16(a & 0x55555555u), x); S1 = mul2(S1, W16(c & 0x55555555u), x);
                        x = es::slm_block_load<uint32_t, 64>(at + 512); S0 = mul2(S0, W16((a >> 1) & 0x55555555u), x); S1 = mul2(S1, W16((c >> 1) & 0x55555555u), x); if (j % 2 || j == k1 - 1) add(k2g + j / 2); }
                    es::simd<uint32_t, 8> lw = ld<8>(kl + b * 32 + e * 16); es::simd<half, 16> lh = lw.template bit_cast_view<half>(); es::simd<float, 16> nm = es::convert<float>(lh); es::simd<uint32_t, 16> place(0u, 1u); place = seen >> (place / 4 + e * 4) & 1u; const es::simd_mask<16> hidden = place == 0u;
#pragma unroll
                    for (int h = 0; h < 8; h++) { const int r = kh * 8 + h; es::simd<float, 16> f; f.template select<8, 1>(0) = F0.template select<8, 1>(h * 8); f.template select<8, 1>(8) = F1.template select<8, 1>(h * 8);
                        f = (f + float(of[r])) * nm; f.merge(none, hidden); es::block_store<float, 16>(part + (size_t(tk) * cap + b) * (H * 32) + (kp * 16 + r) * 32 + e * 16, f, any); hi[r] = std::max(float(hi[r]), es::hmax<float>(f)); } } }
            es::atomic_update<es::atomic_op::fmax, float, 16>(best + tk * H + kp * 16, es::simd<uint32_t, 16>(0, 4), hi); });
        launch_esimd<1, 64>(q, size_t(T) * vsp * 4 * UN, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // weights as bytes, with a scale for each head and 32 tokens
            const int all = int(it.get_global_linear_id()), tk = all / (vsp * 4 * UN), id = all % (vsp * 4 * UN), s_ = id / UN, kh = id % UN, blocks = es::block_load<int, 1>(used, any)[0]; F8 M = es::block_load<float, 8>(best + tk * H + kh * 8, any), A = 0.0f, B = 0.0f;
            for (int b = s_ * vb / 4; b < std::min(blocks, (s_ + 1) * vb / 4); b++) { if (sel) { uint32_t seen = 0; { const uint32_t word = es::block_load<uint32_t, 1>(sel + size_t(b / 4) * stride + tk, any)[0]; seen = word >> (b % 4 * 8) & 255u; } if (!seen) { F8 zero = 0.0f; es::block_store<float, 8>(wsc + (size_t(tk) * cap + b) * H + kh * 8, zero, any); continue; } }
                es::simd<uint32_t, 16> lw = ld<16>(vl + b * 32); es::simd<half, 32> lh = lw.template bit_cast_view<half>(); es::simd<float, 32> nm = es::convert<float>(lh); F8 sc = 0.0f; es::simd<int8_t, 256> w = 0; const size_t at = size_t(tk) * cap + b;
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<float, 32> a = es::block_load<float, 32>(part + at * (H * 32) + (kh * 8 + h) * 32, any) - float(M[h]); es::simd_mask<32> on = a >= -20.7f; if (!on.any()) continue; a = es::exp(es::max(a, -24.0f)); a.merge(0.0f, !on); A[h] += es::reduce<float>(a, std::plus<>()); a *= nm; B[h] += es::reduce<float>(a, std::plus<>()); const float m = es::hmax<float>(a) * (1.0f / 127.0f); sc[h] = m; if (m > 0) w.template select<32, 1>(h * 32) = to_bytes<32>(a * (1.0f / m)); }
                es::block_store<int8_t, 256>(wb + at * (H * 32) + kh * 256, w, any); es::block_store<float, 8>(wsc + at * H + kh * 8, sc, any); }
            es::block_store<float, 8>(sums + (size_t(tk) * vsp * 4 + s_) * H * 2 + kh * 16, A, any); es::block_store<float, 8>(sums + (size_t(tk) * vsp * 4 + s_) * H * 2 + kh * 16 + 8, B, any); });
        const int per = (vs + 15) / 16 * 16;
        launch_esimd<16, 64>(q, size_t(T) * (per / 16) * vsp * (UN / 2), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // the weighted sums of the codes: a thread takes 16 digits
            const int whole = int(it.get_global_linear_id()), kp = whole / 16 % (UN / 2), all = whole / 16 / (UN / 2) * 16 + whole % 16, tk = all / (per * vsp), id = all % (per * vsp), s_ = id / per, c = id % per; if (c >= vs) return; const int blocks = es::block_load<int, 1>(used, any)[0]; es::simd<float, 256> a = 0.0f; const bool two = c < v2; const size_t at = two ? size_t(c) * 32 : size_t(v2) * 32 + size_t(c - v2) * 16;
            for (int b = s_ * vb; b < std::min(blocks, (s_ + 1) * vb); b++) { const size_t row = size_t(tk) * cap + b; es::simd<float, 16> sc = es::block_load<float, 16>(wsc + row * H + kp * 16, any); if (!(sc > 0.0f).any()) continue; const uint32_t* code = vcode + size_t(b) * vw + at; es::simd<uint32_t, 32> u; if (two) u = ld<32>(code); else { W16 w = ld<16>(code); u.template select<16, 1>(0) = w & 0x55555555u; u.template select<16, 1>(16) = (w >> 1) & 0x55555555u; }
                es::simd<uint32_t, 128> x = ld<128>(wb + row * (H * 32) + kp * 512);
#pragma unroll
                for (int kh = 0; kh < 2; kh++)
#pragma unroll
                    for (int f = 0; f < 2; f++) { I64 o = mul2(I64(0), u.template select<16, 1>(f * 16), x.template select<64, 1>(kh * 64)); es::simd<float, 64> v = es::convert<float>(o);
#pragma unroll
                        for (int h = 0; h < 8; h++) a.template select<8, 1>(kh * 128 + h * 16 + f * 8) += v.template select<8, 1>(h * 8) * float(sc[kh * 8 + h]); } }
#pragma unroll
            for (int i = 0; i < 4; i++) es::block_store<float, 64>(Zp + ((size_t(tk) * vs + c) * vsp + s_) * (UN * 128) + kp * 256 + i * 64, a.template select<64, 1>(i * 64), any); });
        launch_esimd<64, 65536>(q, size_t(T) * UN, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {  // and back from the code's terms into values
            es::slm_init<65536>(); const int gr = int(it.get_group_linear_id()), tk = gr / UN, un = gr % UN, kh = un / GROUPS, low = un % GROUPS * 8, id = int(it.get_local_linear_id()), b32 = Vn / 32; constexpr int TOP = 40960; es::simd<float, 512> Zs = 0.0f; es::simd<float, 24> own = 0.0f;
            for (int s_ = id; s_ < vsp * 4; s_ += 64) own.template select<16, 1>(8) += es::block_load<float, 16>(sums + (size_t(tk) * vsp * 4 + s_) * H * 2 + un * 16, any);
            es::slm_block_store<float, 8>(TOP + id * 128 + 96, own.template select<8, 1>(16)); es::barrier(); F8 mid = 0.0f; for (int t = 0; t < 64; t++) mid += es::slm_block_load<float, 8>(TOP + t * 128 + 96);
            for (int u = 0; u < 2; u++) { const int cb = id + u * 64; if (cb >= b32) break; es::simd<float, 32> cs = es::block_load<float, 32>(vcs + size_t(kh) * Vn + cb * 32, any);
#pragma unroll
                for (int c = 0; c < 2; c++) { es::simd<float, 128> a = 0.0f; for (int s_ = 0; s_ < vsp; s_++) a += es::block_load<float, 128>(Zp + ((size_t(tk) * vs + cb * 2 + c) * vsp + s_) * (UN * 128) + un * 128, any);
#pragma unroll
                    for (int h = 0; h < 8; h++) { es::simd<float, 16> z = (a.template select<16, 1>(h * 16) - float(mid[h]) * (cb < v32 ? 1.5f : 0.5f)) * cs.template select<16, 1>(c * 16); Zs.template select<16, 1>(u * 256 + h * 32 + c * 16) = z; own[h] = std::max(float(own[h]), es::hmax<float>(es::simd<float, 16>(es::abs(z)))); } } }
            es::slm_block_store<float, 16>(TOP + id * 128, own.template select<16, 1>(0)); es::slm_block_store<float, 8>(TOP + id * 128 + 64, own.template select<8, 1>(16)); es::barrier(); F8 m8 = 0.0f, A = 0.0f, B = 0.0f; for (int t = 0; t < 64; t++) { es::simd<float, 16> o = es::slm_block_load<float, 16>(TOP + t * 128); m8 = es::max(m8, F8(o.template select<8, 1>(0))); A += o.template select<8, 1>(8); B += es::slm_block_load<float, 8>(TOP + t * 128 + 64); } m8 *= 1.0f / 127.0f;
            for (int u = 0; u < 2; u++) { const int cb = id + u * 64; if (cb >= b32) break; es::simd<int8_t, 256> o;
#pragma unroll
                for (int h = 0; h < 8; h++) o.template select<32, 1>(h * 32) = to_bytes<32>(Zs.template select<32, 1>(u * 256 + h * 32) * (m8[h] > 0 ? 1.0f / float(m8[h]) : 0.0f)); es::slm_block_store<uint32_t, 64>(cb * 256, o.template bit_cast_view<uint32_t>()); }
            es::barrier(); if (id == 0) { const F8 hi = es::block_load<float, 8>(best + tk * H + un * 8, any);
#pragma unroll
                for (int h = 0; h < std::min(8, PER); h++) if (low + h < PER) { es::block_store<float, 1>(Top + tk * HEADS + kh * PER + low + h, es::simd<float, 1>(float(hi[h])), any); es::block_store<float, 1>(Sum + tk * HEADS + kh * PER + low + h, es::simd<float, 1>(float(A[h])), any); } } if (id >= 32) return;
            I64 S = 0; const int8_t* w = vt + size_t(kh) * D * Vn + size_t(id) * Vn * 8; for (int c = 0; c < b32; c++) { es::simd<uint32_t, 64> x = es::slm_block_load<uint32_t, 64>(c * 256); es::simd<int8_t, 256> t = es::block_load<int8_t, 256>(w + size_t(c) * 256, any); S = mul8(S, t, es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
            es::simd<float, 64> f = es::convert<float>(S); F8 rs = es::block_load<float, 8>(vrs + kh * D + id * 8, any), off = es::block_load<float, 8>(vof + kh * D + id * 8, any);
#pragma unroll
            for (int h = 0; h < std::min(8, PER); h++) if (low + h < PER) { F8 o = f.template select<8, 1>(h * 8) * rs * float(m8[h]) + off * float(B[h]); es::block_store<float, 8>(Val + (size_t(tk) * HEADS + kh * PER + low + h) * D + id * 8, o, any); } });
    }
    std::vector<uint32_t> codes(int k) const { std::vector<uint32_t> v(s[k].words * (k == 0 ? packed / 8 : packed / BLOCK)); q.memcpy(v.data(), s[k].code, v.size() * 4).wait(); return v; }  // for tests and saved conversations
};

// What the engine uses: the packed tokens of all layers, and what joins them with a slice of a prompt.
template <int KVH, int HEADS> class Cache {
    using P = Part<KVH, HEADS>; sycl::queue& q; std::vector<void*> mine; Scratch w; std::vector<std::unique_ptr<P>> all; std::vector<int> part_of, first; int most, *idx = nullptr;
    template <class T> T* get(size_t n, bool host = false) { T* p = host ? sycl::malloc_host<T>(n, q) : sycl::malloc_device<T>(n, q); if (!p) throw std::runtime_error("no memory left for RotQuant"); mine.push_back(p); return p; }
    static std::vector<KvHalf> some(const std::vector<KvHalf>& v, int from, int n) { return {v.begin() + from, v.begin() + from + n}; }
    template <class Fn> void each(const std::vector<KvHalf>& k, const std::vector<KvHalf>& v, Fn&& f) { for (size_t i = 0; i < all.size(); i++) f(*all[i], some(k, first[i], first[i + 1] - first[i]), some(v, first[i], first[i + 1] - first[i])); }
    void drop() { q.wait(); all.clear(); w.drop(q); for (void* p : mine) sycl::free(p, q); mine.clear(); }
public:
    static constexpr int SLICE_MOST = 2048, unit = BLOCK; int packed = 0; float *near_top = nullptr, *near_sum = nullptr, *top = nullptr, *sum = nullptr, *val = nullptr;  // near_*: what attn_batch leaves; top, sum, val: what ask() leaves
    int8_t* row_q = nullptr; float* row_s = nullptr;  // room for the questions of at_once() tokens
    Cache(sycl::queue& q_, std::vector<Table>& t, double bits, int tokens, int most_, double keys = .62) : q(q_) {
        const int rows = (tokens + BLOCK - 1) / BLOCK * BLOCK; most = P::at_once(rows, most_); try {
            for (size_t i = 0; i < t.size(); i++) { t[i].set(bits, keys); first.push_back(int(part_of.size())); part_of.resize(part_of.size() + t[i].layers, int(i)); all.push_back(std::make_unique<P>(q, t[i], rows, most_, w)); } first.push_back(int(part_of.size()));
            w.take(q); for (auto& a : all) a->take(w); idx = get<int>(rows, true); row_q = get<int8_t>(size_t(most) * HEADS * D); row_s = get<float>(size_t(most) * HEADS * 4); near_top = get<float>(size_t(SLICE_MOST) * HEADS); near_sum = get<float>(size_t(SLICE_MOST) * HEADS);
        } catch (...) { drop(); throw; } top = all[0]->top; sum = all[0]->sum; val = all[0]->val; }
    ~Cache() { drop(); } Cache(const Cache&) = delete;
    void use(int n) { packed = n; for (auto& a : all) a->use(n); }  // n: a multiple of `unit`. Fewer than before goes back to that point
    uint64_t bytes() const { uint64_t n = w.total; for (auto& a : all) n += a->bytes(); return n; } double per_token() const { double n = 0; for (auto& a : all) n += double(a->per_token()); return n; } int at_once() const { return most; }
    // Packs `count` tokens from row `from` on.
    void encode(const std::vector<KvHalf>& keys, const std::vector<KvHalf>& values, int from, int count) { q.wait(); for (int i = 0; i < count; i++) idx[i] = from + i; each(keys, values, [&](P& a, auto k, auto v) { a.encode(k, v, idx, count); }); packed += count; }
    // Unpacks `count` tokens from token `at` on (both multiples of `unit`) into the rows from `row` on.
    void decode(const std::vector<KvHalf>& keys, const std::vector<KvHalf>& values, int at, int count, int row) { q.wait(); for (int i = 0; i < count; i++) idx[i] = row + i; each(keys, values, [&](P& a, auto k, auto v) { a.decode(k, v, at, count, idx); }); }
    // f(pointer, bytes) for all that n packed tokens consist of (n: a multiple of `unit`): for checkpoints and saved conversations.
    template <class Fn> void raw(int n, Fn&& f) { for (auto& a : all) a->raw(n, f); } size_t raw_bytes(int n) const { size_t b = 0; for (auto& a : all) b += a->raw_bytes(n); return b; }
    void ask(int l, const int8_t* qv, const float* qs, int T, const uint32_t* sel = nullptr, int stride = 0) { const int i = part_of[l]; all[i]->ask(l - first[i], qv, qs, T, sel, stride); }  // as Part::ask; can be recorded
    // A slice of a prompt: qi, qf as attn_prepare_batch leaves them, out as attn_batch does, with near_top and near_sum. Adds what the packed tokens contribute.
    void join_batch(int l, const uint32_t* qi, const float* qf, int n, float* out, const uint32_t* sel = nullptr) {  // sel: as for ask, n words apart
        if (!packed) return; if (n > SLICE_MOST) throw std::logic_error("RotQuant: too long a slice");
        for (int t0 = 0; t0 < n; t0 += most) { const int T = std::min(most, n - t0); int8_t* qv = row_q; float* qs = row_s; const float *nt = near_top + size_t(t0) * HEADS, *ns = near_sum + size_t(t0) * HEADS, *ft = top, *fs = sum, *fv = val; float* o = out + size_t(t0) * HEADS * D;
            q.parallel_for(sycl::range<1>(size_t(T) * HEADS * 64), [=](sycl::id<1> id) { const int w = int(id[0] % 64), row = int(id[0] / 64), tok = t0 + row / HEADS, h = row % HEADS; const size_t b = size_t(h) * (n / 8) + tok / 8; reinterpret_cast<uint32_t*>(qv)[id[0]] = qi[b * 512 + w * 8 + tok % 8]; if (w < 4) qs[row * 4 + w] = qf[b * 32 + w * 8 + tok % 8] * 16.0f; });
            ask(l, qv, qs, T, sel ? sel + t0 : nullptr, n);
            q.parallel_for(sycl::range<1>(size_t(T) * HEADS * D), [=](sycl::id<1> id) { const size_t i = id[0], r = i / D; const float m = sycl::fmax(nt[r], ft[r]), a = sycl::exp(nt[r] - m) * ns[r], b = sycl::exp(ft[r] - m); o[i] = ((a > 0 ? a * o[i] : 0.0f) + b * fv[i]) / (a + b * fs[r]); }); }
    }
};
} // namespace b4a::rot
