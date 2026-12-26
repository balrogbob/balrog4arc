// Checks and times cpu_ffn.hpp on the feed-forward matrices of a real dense model. Needs no GPU.   bench_ffn model.gguf E FF [layers]
#include "mixed_format.hpp"
#include "gguf.hpp"
#include "cpu_ffn.hpp"
#include <cstdio>
#include <random>
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
template <int E, int FF> int go(const char* path, int layers) {
    Gguf f(path); int bad = 0, done = 0; std::mt19937 rng(3); std::normal_distribution<float> nd; const int T = 16; cpu::Pool pool{int(std::thread::hardware_concurrency())}; cpu::use_fast_cores(); printf("%d threads\n", pool.size());
    for (int l = 0; l < 200 && done < layers; l++) { const std::string b = "blk." + std::to_string(l) + ".ffn_"; if (!f.tensors.count(b + "gate.weight")) break; cpu::FfnWeights w{}; std::vector<uint8_t> src[3], card[3]; uint32_t ty[3]; bool ok = true; size_t bytes = 0; int i = 0;
        for (const char* n : {"gate", "up", "down"}) ok = ok && cpu::ffn_type(f.at(b + n + ".weight").type); if (!ok) continue; done++;
        for (const char* n : {"gate", "up", "down"}) { const Tensor& t = f.at(b + n + ".weight"); const int K = i == 2 ? FF : E, N = i == 2 ? E : FF, U = K / 256; ty[i] = t.type; src[i].resize(t.bytes); f.read(t.offset, src[i].data(), t.bytes); bytes += t.bytes; const size_t rb = t.bytes / N;
            with_mfmt(t.type, [&]<MFmt F> { card[i].resize(m_bytes<F>(N, K)); for (int r = 0; r < N; r++) for (int u = 0; u < U; u++) m_pack<F>(src[i].data() + r * rb + u * (rb / U), card[i].data() + (size_t(r / 16) * U + u) * m_unit<F>(), r % 16); }); i++; }
        w = {card[0].data(), card[1].data(), card[2].data(), ty[0], ty[1], ty[2]};
        std::vector<float> x(size_t(T) * E), y(x.size()); for (auto& v : x) v = nd(rng); std::vector<int8_t> q(x.size()), one(E); std::vector<float> d(size_t(T) * E / 128), d1(E / 32), s1(E / 32); std::vector<float> seen(x.size());
        for (int t = 0; t < T; t++) { cpu::to_int8(&x[size_t(t) * E], E, 128, one.data(), d1.data(), s1.data()); for (int c = 0; c < E / 32; c++) { std::memcpy(&q[size_t(t / 8) * E * 8 + size_t(c) * 256 + t % 8 * 32], &one[c * 32], 32); d[size_t(t / 8) * (E / 16) + c / 4 * 8 + t % 8] = d1[c]; for (int k = 0; k < 32; k++) seen[size_t(t) * E + c * 32 + k] = one[c * 32 + k] * d1[c]; } }
        if (!cpu::Ffn<E, FF>().run(pool, w, q.data(), d.data(), T, y.data())) { printf("no kernel\n"); return 1; }
        // plain arithmetic for two of the tokens
        double worst = 0; for (int t : {0, 13}) { std::vector<float> h(FF), row(FF), hq(FF); std::vector<int8_t> hi(FF); std::vector<float> hd(FF / 32), hs(FF / 32); auto mul = [&](int m, const float* v, int K, int r) { any_row(ty[m], src[m].data() + r * (src[m].size() / (m == 2 ? E : FF)), K, row.data()); double z = 0; for (int c = 0; c < K; c++) z += double(row[c]) * v[c]; return z; };
            for (int r = 0; r < FF; r++) { const double g = mul(0, &seen[size_t(t) * E], E, r), u = mul(1, &seen[size_t(t) * E], E, r); h[r] = float(g / (1 + std::exp(-g)) * u); } cpu::to_int8(h.data(), FF, 128, hi.data(), hd.data(), hs.data()); for (int c = 0; c < FF; c++) hq[c] = hi[c] * hd[c / 32]; double top = 0, e = 0; for (int r = 0; r < E; r++) { const double z = mul(2, hq.data(), FF, r); top = std::max(top, std::fabs(z)); e = std::max(e, std::fabs(z - y[size_t(t) * E + r])); } worst = std::max(worst, e / top); }
        const bool fine = worst < 1e-3; bad += !fine; printf("layer %d, formats %u %u %u, %.0f MB: %s (error %.1e) |", l, ty[0], ty[1], ty[2], bytes / 1e6, fine ? "ok" : "WRONG", worst); cpu::Ffn<E, FF> run; pool.awake(true);
        for (int n : {1, 4, 8, 16}) { run.run(pool, w, q.data(), d.data(), n, y.data()); const double t0 = secs(); int k = 0; for (; k < 5 || secs() - t0 < 0.6; k++) run.run(pool, w, q.data(), d.data(), n, y.data()); printf(" %d: %.1f ms", n, (secs() - t0) / k * 1e3); } pool.awake(false); printf("\n"); fflush(stdout); }
    return bad || !done;
}
int main(int c, char** v) { if (c < 4) return 2; const int e = atoi(v[2]), ff = atoi(v[3]), n = c > 4 ? atoi(v[4]) : 3; try { return e == 6656 && ff == 19968 ? go<6656, 19968>(v[1], n) : e == 5120 && ff == 17408 ? go<5120, 17408>(v[1], n) : 2; } catch (std::exception& x) { printf("%s\n", x.what()); return 1; } }
