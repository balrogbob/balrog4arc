// How fast can the CPU attend to cached rows that lie in RAM, and is the result right? See cpu_attn.hpp. Needs no GPU.
// Usage: bench_cpu_attn [rows, 98304] [layers, 10] [only this many threads]
#include "mixed_format.hpp"
#include "cpu_kernels.hpp"
#include "cpu_attn.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
using namespace b4a;
static constexpr int KVH = 2, R = 8; static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static float level(int x) { constexpr int l[8] = {6, 18, 31, 44, 58, 75, 97, 127}; return float(x & 8 ? -l[x & 7] : l[x & 7]); }
template <bool TQ> struct Cache { static constexpr int KW = TQ ? 128 : 256, G = TQ ? 2 : 4; std::vector<uint8_t> k, v; std::vector<uint16_t> ks, vs; int n;
    Cache(cpu::Pool& pool, int n_, int seed) : k(size_t(n_) * KVH * KW), v(k.size()), ks(size_t(n_) * KVH * G), vs(ks.size()), n(n_) { pool.run(64, [&](int j) { std::mt19937_64 r(seed * 64 + j); for (auto* x : {&k, &v}) for (size_t i = x->size() / 64 * j; i < x->size() / 64 * (j + 1); i += 8) { uint64_t y = r(); if (!TQ) for (int b = 0; b < 8; b++) if ((y >> (8 * b) & 255) == 128) y ^= uint64_t(1) << (8 * b); std::memcpy(&(*x)[i], &y, 8); }
        for (size_t i = ks.size() / 64 * j; i < ks.size() / 64 * (j + 1); i++) { ks[i] = uint16_t(0x3800 + (r() & 0x3FF)); vs[i] = uint16_t(0x3400 + (r() & 0x3FF)); } }); }
    cpu::Rows rows() const { return {k.data(), v.data(), ks.data(), vs.data(), n}; }
    float value(const std::vector<uint8_t>& d, const std::vector<uint16_t>& s, size_t row, int i) const { const uint16_t h = s[row * G + i / (256 / G)]; const float f = float((h & 0x3FF) + 1024) * std::ldexp(1.0f, (h >> 10) - 25); if (!TQ) return float(int8_t(d[row * 256 + i])) * f;
        const uint8_t *p = &d[row * 128]; const int b = i / 16 * 4 + i % 4, pair = i % 16 / 4; return level((p[b] >> (2 * pair) & 3) | (p[64 + b] >> (2 * pair) & 3) << 2) * f; }
};
template <bool TQ> static bool right(cpu::Pool& pool, int T, float spread, bool again) {
    constexpr int G = Cache<TQ>::G; const int C = R * T, grown = 9; int n = 1301; Cache<TQ> c(pool, 1344, 7); c.n = n; std::mt19937 r(3); std::vector<int8_t> q(size_t(KVH) * C * 256); for (auto& x : q) x = int8_t(int(r() % 255) - 127); std::vector<float> qs(size_t(KVH) * C * G); for (auto& x : qs) x = spread / 60000.0f * (1.0f + (r() % 100) / 200.0f); std::vector<int> until(C); for (int i = 0; i < C; i++) until[i] = n - T + i / R;
    cpu::Attention<KVH, TQ> a(C); std::vector<float> top(KVH * C), sum(KVH * C), val(size_t(KVH) * C * 256); cpu::Picks picks; a.run(pool, c.rows(), q.data(), qs.data(), until.data(), top.data(), sum.data(), val.data(), &picks, false, n - T); double worst = 0, topw = 0;
    // again: as after a rejected draft, the last pass's rows are others now, and more have come; the choice made before must still do
    if (again) { const int from = n - T; n += grown; c.n = n; for (size_t i = size_t(from) * KVH * Cache<TQ>::KW; i < size_t(n) * KVH * Cache<TQ>::KW; i++) { c.k[i] = uint8_t(c.k[i] * 5 + 1); if (c.k[i] == 128) c.k[i] = 0; c.v[i] = uint8_t(c.v[i] ^ 0x15); if (c.v[i] == 128) c.v[i] = 0; } for (int i = 0; i < C; i++) until[i] = n - T + i / R; a.run(pool, c.rows(), q.data(), qs.data(), until.data(), top.data(), sum.data(), val.data(), &picks, true); }
    for (int k = 0; k < KVH; k++) for (int i = 0; i < C; i++) { std::vector<double> s(n, -1e300); double m = -1e300; for (int p = 0; p <= until[i] && p < n; p++) { double x = 0; for (int j = 0; j < 256; j++) x += double(c.value(c.k, c.ks, size_t(p) * KVH + k, j)) * q[size_t(k * C + i) * 256 + j] * qs[(k * C + i) * G + j / (256 / G)]; s[p] = x; m = std::max(m, x); }
        double w = 0; std::vector<double> o(256); for (int p = 0; p < n; p++) if (s[p] > -1e299) { const double e = std::exp(s[p] - m); w += e; for (int j = 0; j < 256; j++) o[j] += e * c.value(c.v, c.vs, size_t(p) * KVH + k, j); } double err = 0, len = 0; for (int j = 0; j < 256; j++) { const double y = val[size_t(k * C + i) * 256 + j] / sum[k * C + i]; err += (y - o[j] / w) * (y - o[j] / w); len += o[j] / w * (o[j] / w); }
        worst = std::max(worst, std::sqrt(err / len)); topw = std::max(topw, std::abs(top[k * C + i] - m) / std::max(1.0, std::abs(m))); }
    const bool ok = worst < 1e-4 && topw < 1e-5; printf("%s %s%s, %d token%s, spread %4.1f: largest error of the output %.1e, of the top score %.1e\n", ok ? "PASS" : "FAIL", TQ ? "tq4 " : "int8", again ? ", rows picked before" : "", T, T > 1 ? "s" : " ", spread, worst, topw); return ok;
}
template <bool TQ> static void speed(int n, int layers, int only) {
    constexpr int G = Cache<TQ>::G; std::vector<std::unique_ptr<Cache<TQ>>> c; { cpu::Pool all(6); all.awake(true); for (int l = 0; l < layers; l++) c.push_back(std::make_unique<Cache<TQ>>(all, n, l)); } const double gb = double(n) * KVH * layers * (Cache<TQ>::KW + 2 * G) / 1e9; std::mt19937 r(3);
    for (int threads : {4, 6, 8, 12}) { if (only && threads != only) continue; cpu::Pool pool(threads); if (pool.size() < threads) continue; pool.awake(true);
        for (int T : {1, 4}) for (float spread : {0.01f, 8.0f}) { const int C = R * T; std::vector<int8_t> q(size_t(KVH) * C * 256); for (auto& x : q) x = int8_t(int(r() % 255) - 127); std::vector<float> qs(size_t(KVH) * C * G, spread / 60000.0f); std::vector<int> until(C, n); cpu::Attention<KVH, TQ> a(C); std::vector<float> top(KVH * C), sum(KVH * C), val(size_t(KVH) * C * 256); double best = 1e9, s0 = 0, s1 = 0; int64_t seen = 0;
            for (int rep = 0; rep < 4; rep++) { a.spent[0] = a.spent[1] = 0; a.counted = 0; const double t = secs(); for (auto& x : c) a.run(pool, x->rows(), q.data(), qs.data(), until.data(), top.data(), sum.data(), val.data()); const double d = secs() - t; if (d < best) best = d, s0 = a.spent[0], s1 = a.spent[1], seen = a.counted; }
            std::vector<cpu::Picks> picks(layers); for (int l = 0; l < layers; l++) a.run(pool, c[l]->rows(), q.data(), qs.data(), until.data(), top.data(), sum.data(), val.data(), &picks[l], false, n - T); double few = 1e9; for (int rep = 0; rep < 4; rep++) { const double t = secs(); for (int l = 0; l < layers; l++) a.run(pool, c[l]->rows(), q.data(), qs.data(), until.data(), top.data(), sum.data(), val.data(), &picks[l], true); few = std::min(few, secs() - t); }
            const double share = double(seen) / (double(n) * KVH * layers); printf("%s %6d rows, %2d threads, %d token%s: %6.1f ms a pass (scores %5.1f, values %5.1f), %5.1f %% of the rows count, %5.1f GB/s | with the rows picked before %6.1f ms\n", TQ ? "tq4 " : "int8", n, threads, T, T > 1 ? "s" : " ", best * 1e3, s0 * 1e3, s1 * 1e3, share * 100, gb * (1 + share) / best, few * 1e3); fflush(stdout); } }
}
int main(int argc, char** argv) {
    if (cpu::isa() != cpu::Isa::Vnni) { puts("this processor has no AVX-VNNI"); return 1; } const int n = argc > 1 ? std::atoi(argv[1]) : 98304, layers = argc > 2 ? std::atoi(argv[2]) : 10, only = argc > 3 ? std::atoi(argv[3]) : 0; bool ok = true;
    { cpu::Pool pool(6); pool.awake(true); for (int T : {1, 4}) for (float s : {0.01f, 1.0f, 8.0f}) for (bool again : {false, true}) { ok &= right<false>(pool, T, s, again); ok &= right<true>(pool, T, s, again); } } if (!ok) return 1; speed<false>(n, layers, only); speed<true>(n, layers, only);
}
