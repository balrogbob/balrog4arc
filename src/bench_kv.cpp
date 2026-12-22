// Attention while writing, by itself: the kernel with one head per thread against the shared one of kernels_team.hpp, for each layout of heads and cache format.
// Checks that both give the same result, and times them. bench_kv [cached rows [rows in VRAM]]. The cache is an eighth longer than what is in use, and holds NaN
// there. "alike": all weights are about the same, so every value is read. "peaked": few count, as in real text.
#include "kernels_team.hpp"
#include <chrono>
#include <cstdio>
#include <random>
using namespace b4a;
constexpr int D = 256, ROT = 64, MOST = 4; static int n = 131072, used = 0, near_ = 0; static bool bad = false;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static uint8_t* cells[2]; static int8_t* far_[2]; static half *sc[2], *fsc[2]; static float *big, *room; static size_t room_n;
static float tail = 0;  // > 0: the strength of 1 row in 1,024; all others are far weaker and alike
template <int H, int KVH, KvQ F, KvQ V, int T> static void run(sycl::queue& q, bool peaked) {
    if (team_floats<H, KVH, T>(n) > room_n) return; std::vector<void*> mine; auto dev = [&]<class X>(X, size_t m) { X* p = sycl::malloc_device<X>(m, q); mine.push_back(p); return p; }; std::mt19937 rng(5); std::normal_distribution<float> nd;
    std::vector<float> qg(size_t(T) * H * 2 * D); for (auto& x : qg) x = nd(rng); std::vector<Step<ROT>> st(T); for (int t = 0; t < T; t++) { st[t].pos = used - T + t; for (int i = 0; i < ROT / 2; i++) st[t].c[i] = 1, st[t].s[i] = 0; }
    auto *dq = dev(0.f, qg.size()), *one = dev(0.f, D), *qs = dev(0.f, T * H * 4), *kin = dev(0.f, T * KVH * D), *o1 = dev(0.f, T * H * D), *o2 = dev(0.f, T * H * D); auto* qv = dev(int8_t(), T * H * D); auto* ds = dev(Step<ROT>(), T);
    q.memcpy(dq, qg.data(), qg.size() * 4); q.memcpy(ds, st.data(), T * sizeof(Step<ROT>)); q.fill(one, 1.0f, D); q.memcpy(kin, qg.data(), size_t(T) * KVH * D * 4).wait();
    KvHalf h[2]; for (int i = 0; i < 2; i++) { const KvQ f = i ? V : F; h[i] = {{reinterpret_cast<int8_t*>(cells[i]), far_[i]}, {sc[i], fsc[i]}, near_, f}; const size_t w = size_t(KVH) * kv_scales(f); const half v = half(i ? 0.01f : !peaked ? 0.0f : f == KvQ::Int4 ? 1.9f : f == KvQ::TQ2 ? 1.2f : 0.12f), nan = half(std::numeric_limits<float>::quiet_NaN());
        auto fill = [&](half* p, int a, int b) { const int m = std::clamp(used, a, b); if (m > a) q.fill(p, v, (m - a) * w); if (b > m) q.fill(p + (m - a) * w, nan, (b - m) * w); }; fill(sc[i], 0, near_); if (near_ < n) { fill(fsc[i], near_, n); q.memcpy(far_[i], cells[i] + size_t(near_) * KVH * kv_bytes(f), size_t(n - near_) * KVH * kv_bytes(f)); } }
    if (tail > 0) { const size_t w = size_t(KVH) * kv_scales(F); q.fill(sc[0], half(0), size_t(std::min(used, near_)) * w); for (int p = 500; p < std::min(used, near_); p += 1024) q.fill(sc[0] + p * w, half(tail), w); q.wait(); }
    attn_prepare<D, H, KVH, ROT, F, V, T>(q, dq, kin, kin, one, one, 1e-6f, ds, qv, qs, h[0], h[1]); q.wait();
    int parts = std::min(256, n / 16), runs = (n + 16 * parts - 1) / (16 * parts); const size_t P = size_t(T) * H * 256; float *pm = big, *ps = big + P, *pv = big + 2 * P;
    auto old = [&] { attn_score<D, H, KVH, F, V, T>(q, qv, qs, h[0], h[1], ds, parts, runs, pm, ps, pv); }; TeamShape s(n, 1); auto shared = [&] { s = attn_team<D, H, KVH, F, V, T>(q, qv, qs, h[0], h[1], ds, n, pm, ps, pv, room); };
    auto out = [&](float* o) { attn_out<D, H, V, T, float*>(q, dq, ds, parts, runs, pm, ps, pv, o); q.wait(); }; auto time = [&](auto&& f) { f(); q.wait(); double t = 1e9; for (int i = 0; i < 4; i++) { const double a = secs(); for (int j = 0; j < 4; j++) f(); q.wait(); t = std::min(t, (secs() - a) / 4); } return t * 1e3; };
    const double a = time(old); out(o1); const double b = time(shared); parts = s.parts; runs = s.sub * s.span / 16; out(o2); std::vector<float> x(size_t(T) * H * D), y(x.size()); q.memcpy(x.data(), o1, x.size() * 4); q.memcpy(y.data(), o2, y.size() * 4).wait(); double e = 0, m = 0; for (size_t i = 0; i < x.size(); i++) e += (x[i] - y[i]) * double(x[i] - y[i]), m += double(x[i]) * x[i];
    const double diff = std::sqrt(e / m); const bool ok = diff < 0.001; bad |= !ok; printf("%d/%d %-4s %-4s %d tokens %s | one head a thread %6.3f ms | shared %6.3f | %4.2f x | difference %.2g%s\n", H, KVH, kv_name(F), kv_name(V), T, peaked ? "peaked" : "alike ", a, b, a / b, diff, ok ? "" : "  WRONG"); for (void* p : mine) sycl::free(p, q);
}
template <int H, int KVH> static void heads(sycl::queue& q) { for (bool peaked : {false, true}) { run<H, KVH, KvQ::Int8, KvQ::Int8, 1>(q, peaked); run<H, KVH, KvQ::Int4, KvQ::Int4, 1>(q, peaked); run<H, KVH, KvQ::TQ4, KvQ::TQ4, 1>(q, peaked); run<H, KVH, KvQ::Int8, KvQ::Int8, 4>(q, peaked); run<H, KVH, KvQ::Int4, KvQ::Int4, 4>(q, peaked); run<H, KVH, KvQ::TQ4, KvQ::TQ4, 4>(q, peaked); } }
int main(int argc, char** argv) { setvbuf(stdout, nullptr, _IONBF, 0);
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()}; check_device(q.get_device()); if (argc > 1) n = std::atoi(argv[1]) / 16 * 16; near_ = argc > 2 ? std::atoi(argv[2]) / 16 * 16 : n; used = n - n / 8 - 3; const size_t bytes = size_t(n) * MOST * 256; std::vector<uint32_t> r(bytes / 4); std::mt19937 rng(3); for (auto& x : r) x = rng();
    for (auto& x : r) for (int b = 0; b < 4; b++) if ((x >> (8 * b) & 255) == 128) x ^= 1u << (8 * b);
    const size_t far = size_t(n - near_) * MOST; for (int i = 0; i < 2; i++) { cells[i] = sycl::malloc_device<uint8_t>(bytes, q); sc[i] = sycl::malloc_device<half>(size_t(n) * MOST * 4, q); if (far) far_[i] = sycl::malloc_host<int8_t>(far * 256, q), fsc[i] = sycl::malloc_host<half>(far * 4, q); q.memcpy(cells[i], r.data(), bytes).wait(); std::rotate(r.begin(), r.begin() + 12345, r.end()); }
    big = sycl::malloc_device<float>(size_t(8) * 24 * 256 * (D + 2), q); room_n = size_t(200) << 20 >> 2; room = sycl::malloc_device<float>(room_n, q); if (!cells[1] || !sc[1] || !big || !room) { puts("no memory"); return 1; }
    heads<16, 2>(q); heads<24, 2>(q); heads<24, 4>(q); heads<16, 4>(q); for (bool peaked : {false, true}) { run<16, 2, KvQ::Int8, KvQ::Int4, 2>(q, peaked); run<16, 2, KvQ::TQ3, KvQ::TQ3, 2>(q, peaked); run<16, 2, KvQ::TQ2, KvQ::TQ2, 2>(q, peaked); run<16, 2, KvQ::TQ4, KvQ::TQ2, 2>(q, peaked); run<16, 2, KvQ::TQ3, KvQ::TQ2, 2>(q, peaked); run<16, 2, KvQ::TQ4, KvQ::TQ3, 2>(q, peaked); run<16, 2, KvQ::TQ3, KvQ::TQ3, 1>(q, peaked); run<16, 2, KvQ::TQ2, KvQ::TQ2, 1>(q, peaked); run<24, 4, KvQ::TQ4, KvQ::TQ4, 8>(q, peaked); }
    for (float t : {0.05f, 0.08f, 0.1f, 0.12f, 0.15f, 0.2f}) { tail = t; printf("faint tail, %.2f: ", t); run<16, 2, KvQ::Int8, KvQ::Int8, 1>(q, false); } tail = 0;
    puts(bad ? "FAILED" : "all the same"); return bad;
}
