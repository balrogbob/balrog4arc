// Checks the expert kernels of kernels_wide.hpp against plain CPU code, on random weights in every format, and times them.
#include "kernels_wide.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace b4a;
constexpr int K = 2560, FF = 640, U = 10, NE = 24;  // experts here
static int bad = 0; static std::mt19937 rng(11);
static void check(const char* what, double err, double limit) { printf("  %-22s %s (error %.2g, limit %.2g)\n", what, err <= limit ? "ok" : "WRONG", err, limit); bad += !(err <= limit); }
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static void put16(uint8_t* p, float f) { const sycl::half h(f); std::memcpy(p, &h, 2); }

int main() { setvbuf(stdout, nullptr, _IONBF, 0); puts("start");
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()}; std::normal_distribution<float> nd; auto dev = [&]<class T>(T, size_t n) { auto* p = sycl::malloc_device<T>(n, q); q.memset(p, 0, n * sizeof(T)).wait(); return p; };
    auto up = [&](const auto& v) { auto* p = sycl::malloc_device<std::remove_cvref_t<decltype(v[0])>>(v.size(), q); q.memcpy(p, v.data(), v.size() * sizeof(v[0])).wait(); return p; };
    const int N = 64; std::vector<float> x(size_t(N) * K); for (auto& v : x) v = nd(rng); auto* dx = up(x); auto act = [&](size_t n, int k) { return ActM{dev(int8_t(), n * k), dev(0.f, n * k / 128), dev(0.f, n * k / 16)}; };
    ActM a = act(N, K); mixed_input<K>(q, N, a, [=](const sycl::sub_group& sg, size_t i) { return blk1(sg, dx + i); }); q.wait();
    std::vector<float> xq(x); for (size_t b = 0; b < x.size(); b += 128) { float mx = 0; for (int i = 0; i < 128; i++) mx = std::max(mx, std::fabs(x[b + i])); for (int i = 0; i < 128; i++) xq[b + i] = std::rint(x[b + i] * 127 / mx) * mx / 127; }
    std::vector<int> ids(size_t(N) * U); std::vector<float> wt(ids.size()); for (int t = 0; t < N; t++) { std::vector<int> o(NE); for (int i = 0; i < NE; i++) o[i] = i; std::shuffle(o.begin(), o.end(), rng); for (int u = 0; u < U; u++) { ids[t * U + u] = o[u]; wt[t * U + u] = 0.02f + 0.03f * u; } }
    auto *dids = up(ids); auto* dwt = up(wt); wide::Mid mid{dev(int8_t(), size_t(8) * U * FF), dev(0.f, size_t(8) * U * FF / 32)};
    auto run = [&]<MFmt F, wide::Down D> {
        constexpr int gt = MTr<F>::type, dt = int(D); const size_t grow = K / 256 * MTr<F>::src, drow = size_t(FF) / wide::cols<D>() * 18, gb = m_bytes<F>(FF, K), blob = (2 * gb + wide::down_bytes<D>(K, FF) + 63) & ~size_t(63);
        std::vector<uint8_t> pack(blob * NE); std::vector<std::vector<float>> G(NE), P(NE), W(NE); std::uniform_int_distribution<int> byte(0, 255);
        for (int e = 0; e < NE; e++) for (int part = 0; part < 3; part++) { const int k = part < 2 ? K : FF, rows = part < 2 ? FF : K; const size_t rb = part < 2 ? grow : drow; std::vector<uint8_t> f(rb * rows); for (auto& c : f) c = uint8_t(byte(rng));
            if (part < 2) for (size_t i = 0; i < f.size(); i += MTr<F>::src) put16(&f[i], 0.0004f * (1 + byte(rng) / 255.f)); else for (size_t i = 0; i < f.size(); i += 18) put16(&f[i], (D == wide::Down::Q2_0 ? 0.05f : 0.001f) * (1 + byte(rng) / 255.f));
            auto& o = part == 0 ? G[e] : part == 1 ? P[e] : W[e]; o.resize(size_t(k) * rows); for (int r = 0; r < rows; r++) any_row(part < 2 ? gt : dt, &f[r * rb], k, &o[size_t(r) * k]); uint8_t* to = &pack[e * blob + part * gb];
            if (part < 2) { for (int r = 0; r < rows; r++) for (int u = 0; u < K / 256; u++) m_pack<F>(&f[r * rb + u * MTr<F>::src], to + (size_t(r / 16) * (K / 256) + u) * m_unit<F>(), r % 16); } else wide::pack_down<D>(f.data(), to, rows, k); }
        auto* dw = up(pack); std::vector<const uint8_t*> ptr(NE); for (int e = 0; e < NE; e++) ptr[e] = dw + e * blob; auto* dp = up(ptr); auto* gtab = up(m_table_data(gt)); auto* dtab = up(m_table_data(23));
        // plain arithmetic
        std::vector<double> want(size_t(N) * K), mids(size_t(N) * U * FF); auto exact = [&](int span, int from) { std::fill(want.begin(), want.end(), 0.0); double big = 0;
            for (int s = 0; s < N * U; s++) { const int e = ids[s], t = s / U; std::vector<double> h(FF); for (int r = 0; r < FF; r++) { double g = 0, u = 0; for (int c = 0; c < K; c++) { g += double(G[e][size_t(r) * K + c]) * xq[size_t(t) * K + c]; u += double(P[e][size_t(r) * K + c]) * xq[size_t(t) * K + c]; } h[r] = g / (1 + std::exp(-g)) * u; }
                for (int r = 0; r < FF; r++) mids[size_t(s) * FF + r] = h[r]; for (int b = 0; b < FF; b += span) { double mx = 0; for (int i = 0; i < span; i++) mx = std::max(mx, std::fabs(h[b + i])); if (mx > 0) for (int i = 0; i < span; i++) h[b + i] = std::rint(h[b + i] * 127 / mx) * mx / 127; }
                for (int r = 0; r < K; r++) { double z = 0; for (int c = 0; c < FF; c++) z += W[e][size_t(r) * FF + c] * h[c]; want[size_t(t) * K + r] += z * wt[s]; } (void)from; } for (double v : want) big = std::max(big, std::fabs(v)); return big; };
        auto worst = [&](const float* y, int n, double big) { std::vector<float> g(size_t(n) * K); q.memcpy(g.data(), y, g.size() * 4).wait(); double e = 0; for (size_t i = 0; i < g.size(); i++) e = std::max(e, std::fabs(g[i] - want[i])); return e / big; };
        printf("%s, down %s: %.2f MB an expert\n", MTr<F>::name, D == wide::Down::Q2_0 ? "Q2_0" : "IQ4_NL", blob / 1e6); auto* y = dev(0.f, size_t(N) * K); double big = exact(32, 0);
        for (int T : {1}) { q.fill(y, 7.0f, size_t(N) * K); auto go = [&] { wide::gate_up<F, K, FF, U>(q, dp, dids, gb, a, mid, gtab); wide::down<D, K, FF, U>(q, dp, dids, dwt, 2 * gb, mid, y, dtab); }; go(); q.wait(); char s[40]; std::snprintf(s, 40, "pass of %d", T); check(s, worst(y, T, big), 0.02);
            { std::vector<int8_t> mq(size_t(T) * U * FF); std::vector<float> md(mq.size() / 32); q.memcpy(mq.data(), mid.q, mq.size()); q.memcpy(md.data(), mid.d, md.size() * 4).wait(); double z = 0, top = 0; for (size_t i = 0; i < mq.size(); i++) { z = std::max(z, std::fabs(mq[i] * md[i / 32] - mids[i])); top = std::max(top, std::fabs(mids[i])); } check("  between the two", z / top, 0.02);
              if (z / top > 0.02 && T == 1) for (int i = 0; i < 640; i += 37) printf("    %d: %.4f, should be %.4f\n", i, mq[i] * md[i / 32], mids[i]); }
            const double t0 = secs(); for (int i = 0; i < 200; i++) go(); q.wait(); printf("    %.1f us a layer\n", (secs() - t0) * 5e3); }
        { big = exact(128, 0); auto* who = dev(int(), 8 * U); auto* slot = dev(int(), 8 * U * 8); auto* hf8 = dev(sycl::half(), size_t(8) * U * 8 * FF); ActM hq = act(size_t(8) * U * 8, FF); auto* ye8 = dev(sycl::half(), size_t(8) * U * K);
          for (int T : {2, 4, 8}) { q.fill(y, 7.0f, size_t(N) * K); auto go = [&] { wide::plan<U>(q, T, dids, who, slot); wide::gate_up_few<F, K, FF, U>(q, T, dp, who, gb, a, hf8, gtab); wide::quant_batch<FF>(q, hf8, 0, T * U * 8, hq); wide::down_few<D, K, FF, U>(q, T, dp, who, slot, dwt, 2 * gb, hq, ye8, dtab); wide::sum_batch<K, U>(q, ye8, T, y); };
            go(); q.wait(); char s[40]; std::snprintf(s, 40, "%d tokens, grouped", T); check(s, worst(y, T, big), 0.02); const double t0 = secs(); for (int i = 0; i < 200; i++) go(); q.wait(); printf("    %.1f us a layer\n", (secs() - t0) * 5e3); }
          for (auto* p : std::initializer_list<void*>{who, slot, hf8, hq.q, hq.d, hq.s, ye8}) sycl::free(p, q); }
        big = exact(128, 0); std::vector<uint32_t> ent; std::vector<wide::Job> jobs; for (int e = 0; e < NE; e++) { const int first = int(ent.size()); for (int s = 0; s < N * U; s++) if (ids[s] == e) ent.push_back(s); while (ent.size() % 16) ent.push_back(ent.back()); for (int i = first; i < int(ent.size()); i += 16) jobs.push_back({ptr[e], i, 0}); }
        auto* den = up(ent); auto* dj = up(jobs); const int M = int(ent.size()); ActM ae = act(M, K), h = act(M, FF); auto *hf = dev(sycl::half(), size_t(M) * FF), *ye = dev(sycl::half(), size_t(N) * U * K); q.fill(y, 7.0f, size_t(N) * K);
        auto batch = [&] { wide::collect<K, U>(q, den, M, a, ae); wide::gate_up_batch<F, K, FF>(q, dj, int(jobs.size()), gb, ae, hf, gtab); wide::quant_batch<FF>(q, hf, 0, M, h); wide::down_batch<D, K, FF>(q, dj, int(jobs.size()), den, dwt, 2 * gb, h, ye, dtab); wide::sum_batch<K, U>(q, ye, N, y); };
        batch(); q.wait(); check("prompt", worst(y, N, big), 0.02); const double t0 = secs(); for (int i = 0; i < 50; i++) batch(); q.wait(); printf("    %.2f ms for %d tokens (%d jobs)\n", (secs() - t0) * 20, N, int(jobs.size()));
        for (auto* p : std::initializer_list<void*>{dw, dp, gtab, dtab, y, den, dj, ae.q, ae.d, ae.s, h.q, h.d, h.s, hf, ye}) sycl::free(p, q); };
    run.operator()<MFmt::IQ3_XXS, wide::Down::IQ4_NL>(); run.operator()<MFmt::IQ2_S, wide::Down::Q2_0>(); run.operator()<MFmt::IQ3_S, wide::Down::IQ4_NL>(); run.operator()<MFmt::IQ4_XS, wide::Down::IQ4_NL>();
    // the router
    { std::vector<float> w(size_t(256) * K); for (auto& v : w) v = nd(rng) * 0.01f; auto* dw = up(w); auto* y = dev(0.f, 8 * 256); wide::route_mv<K, 8>(q, dw, 256, dx, y); std::vector<float> g(8 * 256); q.memcpy(g.data(), y, g.size() * 4).wait(); double e = 0; for (int t = 0; t < 8; t++) for (int r = 0; r < 256; r++) { double z = 0; for (int c = 0; c < K; c++) z += double(w[size_t(r) * K + c]) * x[size_t(t) * K + c]; e = std::max(e, std::fabs(z - g[t * 256 + r])); } printf("router\n"); check("8 tokens", e, 1e-4); }
    printf(bad ? "%d WRONG\n" : "all ok\n", bad); return bad;
}
