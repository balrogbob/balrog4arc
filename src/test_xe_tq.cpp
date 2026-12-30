// The small engines' attention with its cache in int8, 4, 3 and 2 bits, against the same sums in 32-bit floats. No model needed, a few seconds.
// B4A_DEVICE=xe: on the graphics unit in the processor.
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "kernels_xe_tq.hpp"
using namespace b4a;
static int run(int argc, char** argv) {  // a number: only that many bits (0: int8)
    setvbuf(stdout, nullptr, _IONBF, 0);
    const char* want = std::getenv("B4A_DEVICE"); const std::string unit = want && std::string(want) == "xe" ? "Iris" : "Arc"; sycl::device dev; bool found = false;
    for (auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) if (d.get_backend() == sycl::backend::ext_oneapi_level_zero && d.get_info<sycl::info::device::name>().find(unit) != std::string::npos) { dev = d; found = true; break; }
    if (!found) { printf("no such graphics unit\n"); return 1; } sycl::queue q(dev, sycl::property::queue::in_order{}); printf("%s\n", dev.get_info<sycl::info::device::name>().c_str());
    constexpr int H = 24, KH = 8, HD = 128, P = 3, UP = 1500, N = 8, ROWS = 2048; std::mt19937 rng(5); std::normal_distribution<float> d; int bad = 0;
    // Rows as models have them: a few directions in common, some values far larger than the rest, and questions that look for certain rows.
    std::vector<float> k(size_t(UP) * KH * HD), v(k.size()), qq(size_t(N) * H * HD); std::vector<float> big(HD); for (float& b : big) b = std::exp(0.7f * d(rng));
    for (size_t i = 0; i < k.size(); i++) { k[i] = d(rng) * big[i % HD]; v[i] = d(rng) * big[(i * 7) % HD]; }
    for (int n = 0; n < N; n++) for (int h = 0; h < H; h++) { const int at = int(rng() % (UP - N)), too = int(rng() % (UP - N)); for (int i = 0; i < HD; i++) qq[(size_t(n) * H + h) * HD + i] = 0.35f * k[(size_t(at) * KH + h / P) * HD + i] + 0.3f * k[(size_t(too) * KH + h / P) * HD + i] + 0.3f * d(rng); }
    std::vector<float> exact(qq.size()); for (int n = 0; n < N; n++) for (int h = 0; h < H; h++) { const int most = UP - N + n + 1; std::vector<double> s(most); double top = -1e300, z = 0; for (int r = 0; r < most; r++) { double x = 0; for (int i = 0; i < HD; i++) x += double(qq[(size_t(n) * H + h) * HD + i]) * k[(size_t(r) * KH + h / P) * HD + i]; s[r] = x / std::sqrt(double(HD)); top = std::max(top, s[r]); }
        std::vector<double> a(HD); for (int r = 0; r < most; r++) { const double w = std::exp(s[r] - top); z += w; for (int i = 0; i < HD; i++) a[i] += w * v[(size_t(r) * KH + h / P) * HD + i]; } for (int i = 0; i < HD; i++) exact[(size_t(n) * H + h) * HD + i] = float(a[i] / z); }
    auto take = [&]<class T>(T, size_t n) { return sycl::aligned_alloc_device<T>(4096, n, q); }; float *kf = take(0.f, size_t(512) * KH * HD), *vf = take(0.f, size_t(512) * KH * HD), *qf = take(0.f, size_t(512) * H * HD), *qs = take(0.f, size_t(512) * H * 4), *part = take(0.f, size_t(N) * H * 32 * 132), *out = take(0.f, qq.size()), *rec = take(0.f, size_t(N) * H / 2 * xe::REC); int8_t *qi = take(int8_t(0), size_t(512) * H * HD), *xq = take(int8_t(0), qq.size());
    q.memset(qf, 0, size_t(512) * H * HD * 4).wait();
    for (int bits : {0, 4, 3, 2}) { if (argc > 1 && std::atoi(argv[1]) != bits) continue; xe::Cache<HD> c{take(int8_t(0), size_t(KH) * ROWS * HD), take(int8_t(0), size_t(KH) * ROWS * HD), take(0.f, size_t(KH) * ROWS * 4), take(0.f, size_t(KH) * ROWS * 4), ROWS};
        auto with = [&](auto&& f) { if (bits == 4) f(std::integral_constant<int, 4>{}); else if (bits == 3) f(std::integral_constant<int, 3>{}); else f(std::integral_constant<int, 2>{}); };
        for (int p = 0; p < UP;) { const int n = p < UP - N ? std::min(500, UP - N - p) : N; q.memcpy(kf, k.data() + size_t(p) * KH * HD, size_t(n) * KH * HD * 4); q.memcpy(vf, v.data() + size_t(p) * KH * HD, size_t(n) * KH * HD * 4); if (p == UP - N) q.memcpy(qf, qq.data(), qq.size() * 4); q.wait();
            if (!bits) xe::prepare<HD>(q, qf, kf, vf, nullptr, p, n, H, KH, qi, qs, c); else with([&](auto B) { xe::prepare_tq<B()>(q, qf, kf, vf, p, n, H, KH, qi, qs, c); }); q.wait_and_throw(); p += n; }
        for (int chunk : {128, 1024}) { int chunks = 0; if (!bits) { chunks = xe::attend<HD, P>(q, qi, qs, c, UP - N, N, H, KH, chunk, part, out); xe::join_quant<HD>(q, part, chunks, H, N, xq, rec); } else with([&](auto B) { chunks = xe::attend_tq<B(), P>(q, qi, qs, c, UP - N, N, H, KH, chunk, part); xe::join_tq(q, part, chunks, H, N, out); xe::join_quant_tq(q, part, chunks, H, N, xq, rec); });
            std::vector<float> o(qq.size()), r(size_t(N) * H / 2 * xe::REC); std::vector<int8_t> b(qq.size()); q.memcpy(o.data(), out, o.size() * 4); q.memcpy(b.data(), xq, b.size()); q.memcpy(r.data(), rec, r.size() * 4).wait_and_throw();
            double e = 0, t = 0, small = 0; for (size_t i = 0; i < o.size(); i++) { e += (o[i] - exact[i]) * (o[i] - exact[i]); t += double(exact[i]) * exact[i]; const size_t s = i / 256; const int part32 = int(i % 256) / 32; const double y = b[i] * r[s * xe::REC + part32 / 4 * 16 + 8 + part32 % 4]; small += (y - o[i]) * (y - o[i]); }
            const double off = std::sqrt(e / t), join = std::sqrt(small / t), room = bits == 0 ? 0.03 : bits == 4 ? 0.25 : bits == 3 ? 0.45 : 0.8; const bool fine = off < room && join < 0.02; bad += !fine; printf("  %s %d bits, chunks of %4d: off by %.4f (at most %.2f), int8 copy %.4f, %zu bytes a row\n", fine ? "ok   " : "WRONG", bits ? bits : 8, chunk, off, room, join, 2 * xe::cache_row(bits)); }
        for (void* p : {(void*)c.k, (void*)c.v, (void*)c.ks, (void*)c.vs}) sycl::free(p, q); }
    // As LFM3 uses it: keys and questions normed and turned to their positions, and a window. The smaller formats against int8.
    { std::vector<float> turns(size_t(ROWS) * HD), nq(HD), nk(HD); for (int p = 0; p < ROWS; p++) for (int i = 0; i < HD / 2; i++) { const double a = p * std::pow(1e6, -2.0 * i / HD); turns[size_t(p) * HD + i] = float(std::cos(a)); turns[size_t(p) * HD + HD / 2 + i] = float(std::sin(a)); } for (int i = 0; i < HD; i++) nq[i] = 1.2f + 0.1f * d(rng), nk[i] = 1.2f + 0.1f * d(rng);
        auto up = [&](const std::vector<float>& a) { float* p = take(0.f, a.size()); q.memcpy(p, a.data(), a.size() * 4).wait(); return p; }; float *cs = up(turns), *qn = up(nq), *kn = up(nk);
        for (int window : {1 << 30, 256}) { std::vector<float> first; for (int bits : {0, 4, 3, 2}) { xe::Cache<HD> c{take(int8_t(0), size_t(KH) * ROWS * HD), take(int8_t(0), size_t(KH) * ROWS * HD), take(0.f, size_t(KH) * ROWS * 4), take(0.f, size_t(KH) * ROWS * 4), ROWS};
                auto with = [&](auto&& f) { if (bits == 4) f(std::integral_constant<int, 4>{}); else if (bits == 3) f(std::integral_constant<int, 3>{}); else f(std::integral_constant<int, 2>{}); };
                for (int p = 0; p < UP;) { const int n = p < UP - N ? std::min(500, UP - N - p) : N; q.memcpy(kf, k.data() + size_t(p) * KH * HD, size_t(n) * KH * HD * 4); q.memcpy(vf, v.data() + size_t(p) * KH * HD, size_t(n) * KH * HD * 4); if (p == UP - N) q.memcpy(qf, qq.data(), qq.size() * 4); q.wait();
                    if (!bits) xe::prepare<HD>(q, qf, kf, vf, cs, p, n, H, KH, qi, qs, c, qn, kn, 1e-5f); else with([&](auto B) { xe::prepare_tq<B()>(q, qf, kf, vf, p, n, H, KH, qi, qs, c, cs, qn, kn, 1e-5f); }); q.wait_and_throw(); p += n; }
                for (int chunk : {128, 1024}) { if (!bits) xe::attend<HD, P>(q, qi, qs, c, UP - N, N, H, KH, chunk, part, out, window); else with([&](auto B) { const int chunks = xe::attend_tq<B(), P>(q, qi, qs, c, UP - N, N, H, KH, chunk, part, window); xe::join_tq(q, part, chunks, H, N, out); });
                    std::vector<float> o(qq.size()); q.memcpy(o.data(), out, o.size() * 4).wait_and_throw(); if (first.empty()) first = o; double e = 0, t = 0; for (size_t i = 0; i < o.size(); i++) { e += (o[i] - first[i]) * (o[i] - first[i]); t += double(first[i]) * first[i]; }
                    const double off = std::sqrt(e / t), room = bits == 0 ? 0.01 : bits == 4 ? 0.25 : bits == 3 ? 0.45 : 0.8; const bool fine = off < room; bad += !fine; printf("  %s turned, %s, %d bits, chunks of %4d: off by %.4f (at most %.2f)\n", fine ? "ok   " : "WRONG", window == 256 ? "window of 256" : "all rows", bits ? bits : 8, chunk, off, room); }
                for (void* p : {(void*)c.k, (void*)c.v, (void*)c.ks, (void*)c.vs}) sycl::free(p, q); } } }
    printf(bad ? "%d wrong\n" : "all right\n", bad); return bad != 0;
}
int main(int argc, char** argv) { try { return run(argc, argv); } catch (const std::exception& e) { printf("error: %s\n", e.what()); return 1; } }
