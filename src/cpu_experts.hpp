// Computes experts that are not in VRAM on the CPU, from where they lie in RAM. Their results are small (10 KB a token), the experts are not (2 MB).
#pragma once
#include "cpu_kernels.hpp"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <functional>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace b4a::cpu {
// What the card copies to pinned memory for the CPU (rounded activations, their scales, the experts' shares) can become visible after a flag copied later: seen up to 290 of 1600 times.
// Watching an event is slower than watching memory, so all of it is marked with values that the card never writes, and is complete when no mark is left.
// x: [E / 32 pieces][8 tokens][32], -127 .. 127. d: [piece / 4][8 tokens]. w: [tokens][experts used].
struct Arrivals {
    uint64_t looks = 0, late = 0;  // late: the flag was there, the rest was not
    static void mark(int8_t* x, float* d, float* w, int E, int T, int U) { for (int c = 0; c < E / 32; c++) std::memset(x + size_t(c) * 256, 0x80, size_t(T) * 32); std::memset(d, 0xFF, size_t(E / 16) * 4); std::memset(w, 0xFF, size_t(T) * U * 4); std::atomic_thread_fence(std::memory_order_seq_cst); }
    static bool all(const int8_t* x, const float* d, const float* w, int E, int T, int U) {
        std::atomic_thread_fence(std::memory_order_seq_cst); auto word = [](const void* p) { return *static_cast<const volatile uint32_t*>(p); };
        for (int i = 0; i < T * U; i++) if (word(w + i) == 0xFFFFFFFFu) return false; for (int c = 0; c < E / 128; c++) for (int t = 0; t < T; t++) if (word(d + c * 8 + t) == 0xFFFFFFFFu) return false;
        for (int c = 0; c < E / 32; c++) { const volatile uint64_t* p = reinterpret_cast<const volatile uint64_t*>(x + size_t(c) * 256); uint64_t bad = 0; for (int i = 0; i < T * 4; i++) { const uint64_t v = p[i] ^ 0x8080808080808080ull; bad |= (v - 0x0101010101010101ull) & ~v & 0x8080808080808080ull; } if (bad) return false; }
        return true;
    }
    // false: not here after half a second, then the caller waits for the queue
    bool wait(const int8_t* x, const float* d, const float* w, int E, int T, int U) { looks++; if (all(x, d, w, E, T, U)) return true; late++; const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(500); while (std::chrono::steady_clock::now() < end) if (all(x, d, w, E, T, U)) return true; return false; }
};
// CPUs with fast and slow cores: Windows 10 does not know which work belongs where, and puts threads of a quiet program on the slow ones.
inline const std::vector<unsigned long>& fast_cores() {  // the CPU sets of the fastest class; empty if all are alike
    static const std::vector<unsigned long> v = [] { std::vector<unsigned long> o;
#ifdef _WIN32
        ULONG n = 0; GetSystemCpuSetInformation(nullptr, 0, &n, GetCurrentProcess(), 0); std::vector<uint8_t> b(n); if (!n || !GetSystemCpuSetInformation(reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(b.data()), n, &n, GetCurrentProcess(), 0)) return o; int best = 0, all = 0;
        auto each = [&](auto f) { for (ULONG at = 0; at < n;) { auto* c = reinterpret_cast<SYSTEM_CPU_SET_INFORMATION*>(b.data() + at); if (c->Type == CpuSetInformation) f(c->CpuSet); at += c->Size; } }; each([&](auto& c) { best = std::max(best, int(c.EfficiencyClass)); all++; }); each([&](auto& c) { if (c.EfficiencyClass == best) o.push_back(c.Id); }); if (int(o.size()) == all) o.clear();
#endif
        return o; }();
    return v;
}
inline void use_fast_cores() {  // this thread
#ifdef _WIN32
    if (const auto& c = fast_cores(); !c.empty()) SetThreadSelectedCpuSets(GetCurrentThread(), c.data(), ULONG(c.size())); THREAD_POWER_THROTTLING_STATE s{THREAD_POWER_THROTTLING_CURRENT_VERSION, THREAD_POWER_THROTTLING_EXECUTION_SPEED, 0}; SetThreadInformation(GetCurrentThread(), ThreadPowerThrottling, &s, sizeof s);
#endif
}
// Threads that stay awake during a pass (awake(true)), because a layer's work comes every millisecond or two, and sleep between passes. run() waits for the
// work, not for the threads: one that is late or was put aside by the system finds nothing left to do and holds up nobody. (Waiting for all of them to report
// back took 0.4 ms each time, 60 ms a pass.)
class Pool {
    struct Work { std::atomic<int> done{0}; int jobs = 0; void* what = nullptr; void (*call)(void*, int) = nullptr; };
    std::vector<std::thread> t; Work work[8]; std::atomic<uint64_t> next{0}; uint32_t round = 0; std::atomic<uint32_t> up{0}; std::atomic<bool> stop{false};  // next: number of the round and of its next job
    bool help() { const uint64_t v = next.fetch_add(1, std::memory_order_acq_rel); Work& w = work[(v >> 32) & 7]; const int i = int(uint32_t(v)); if (i >= w.jobs) return false; w.call(w.what, i); w.done.fetch_add(1, std::memory_order_release); return true; }
    bool ready() const { const uint64_t v = next.load(std::memory_order_acquire); return int(uint32_t(v)) < work[(v >> 32) & 7].jobs; }
    void live() { while (!stop) { if (ready()) { while (help()) {} } else if (up.load(std::memory_order_acquire)) for (int i = 0; i < 16; i++) _mm_pause(); else if (!waits_on()) up.wait(0, std::memory_order_acquire); } }
    bool waits_on() { if (!linger_ms) return false; const auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(linger_ms); while (std::chrono::steady_clock::now() < end) { if (stop || ready() || up.load(std::memory_order_acquire)) return true; for (int i = 0; i < 16; i++) _mm_pause(); } return false; }
    const int linger_ms;
public:
    // linger: how long the threads stay awake after a pass, in ms. A small model that takes turns with the graphics card pays more for waking them than for its work.
    explicit Pool(int n, int linger = 0) : linger_ms(linger) { if (!fast_cores().empty()) n = std::min(n, int(fast_cores().size()));  // more would wait for each other: they spin, on those cores only
        for (int i = 1; i < n; i++) t.emplace_back([this] { use_fast_cores(); live(); }); }
    ~Pool() { stop = true; awake(true); for (auto& x : t) x.join(); }
    int size() const { return int(t.size()) + 1; }
    void awake(bool on) { up.store(on, std::memory_order_release); if (on) up.notify_all(); }
    template <class F> void run(int n, F&& f) {  // jobs must be fewer than 2^31; a thread that comes late may still be counting up `next` of a round that is over
        if (n <= 0) return; Work& w = work[++round & 7]; w.done.store(0, std::memory_order_relaxed); w.what = &f; w.call = [](void* p, int i) { (*static_cast<std::remove_reference_t<F>*>(p))(i); }; w.jobs = n; next.store(uint64_t(round) << 32, std::memory_order_release); while (help()) {} while (w.done.load(std::memory_order_acquire) < n) _mm_pause();
    }
};
struct Expert { const uint8_t *gate, *up, *down; size_t card_gu, card_dn; uint32_t gu, dn; };  // card_*: bytes of 16 rows in the card's layout, 0: as in the file
struct Use { int expert, token; float share; };  // expert: an index into a list of Experts; the uses are in its order

// y[token] += share * expert(x[token]) for all uses. K -> FF -> K with SiLU. y must be zeroed by the caller. False: a format without kernels.
template <int K, int FF, bool CLAMP = false> class Experts {  // CLAMP: DeepSeek V4's limits, gate at most 10 and up within -10 .. 10, and rounding exactly as on the card, so that it matters less who computes an expert
    std::vector<float> g, u, h, d, s; std::vector<int8_t> q; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
public:
    double spent[4] = {}; std::atomic<int64_t> busy{0};  // seconds: gate and up, activation, down; and the threads' own time in the first (ns)
    bool run(Pool& pool, const std::vector<Expert>& ex, const std::vector<Use>& uses, const Act* x, int T, float* y) {
        const int N = int(uses.size()), M = int(ex.size()); if (!N) return true; constexpr int PART = FF % 160 ? 128 : 160, P = FF / PART; g.resize(size_t(N) * FF); u.resize(g.size()); h.resize(g.size()); q.resize(g.size()); d.resize(g.size() / 32); s.resize(d.size()); std::atomic<bool> ok{true}; double t = now(); auto lap = [&](int i) { const double n = now(); spent[i] += n - t; t = n; };
        std::vector<int> first(M + 1, N); for (int i = N - 1; i >= 0; i--) first[uses[i].expert] = i; for (int e = M - 1; e >= 0; e--) if (first[e] == N) first[e] = first[e + 1];
        pool.run(M * 2 * P, [&](int j) { const double t1 = now(); const int e = j / (2 * P), side = j / P % 2, a = j % P * PART, n = first[e + 1] - first[e]; if (n <= 0) return; Act in[8]; float* to[8]; for (int i = 0; i < n; i++) { in[i] = x[uses[first[e] + i].token]; to[i] = (side ? &u[0] : &g[0]) + size_t(first[e] + i) * FF; } if (!gate_rows(ex[e].gu, side ? ex[e].up : ex[e].gate, ex[e].card_gu, K, a, a + PART, in, n, to)) ok = false; busy += int64_t((now() - t1) * 1e9); }); lap(0);
        pool.run(N, [&](int i) { const size_t o = size_t(i) * FF; if constexpr (CLAMP) for (int k = 0; k < FF; k++) { g[o + k] = std::min(g[o + k], 10.0f); u[o + k] = std::clamp(u[o + k], -10.0f, 10.0f); } silu_mul(&g[o], &u[o], &h[o], FF); to_int8(&h[o], FF, CLAMP ? 128 : 32, &q[o], &d[o / 32], &s[o / 32]); }); lap(1);
        constexpr int ROWS = K % 320 ? 256 : 320; pool.run(T * (K / ROWS), [&](int j) { const int t = j / (K / ROWS), a = j % (K / ROWS) * ROWS; alignas(32) float out[K]; for (int i = 0; i < N; i++) if (uses[i].token == t) { const size_t o = size_t(i) * FF; const Expert& e = ex[uses[i].expert]; if (!down_rows(e.dn, e.down, e.card_dn, FF, a, a + ROWS, Act{&q[o], &d[o / 32], &s[o / 32]}, out)) { ok = false; return; } add_scaled(out + a, uses[i].share, y + size_t(t) * K + a, ROWS); } }); lap(2);
        return ok;
    }
};
// The same for experts without a gate, K -> FF -> K, with Mistral 5 Nano's activation, rounded as on the card (a scale for 128 columns). Expert: up and down; gate is not used.
template <int K, int FF> class PlainExperts {
    std::vector<float> u, h, d, s, part; std::vector<int8_t> q;
public:
    bool run(Pool& pool, const std::vector<Expert>& ex, const std::vector<Use>& uses, const Act* x, int T, float* y) {
        const int N = int(uses.size()), M = int(ex.size()); if (!N) return true; constexpr int PART = 512, P = FF / PART, ROWS = 128, D = K / ROWS; u.resize(size_t(N) * FF); h.resize(u.size()); q.resize(u.size()); d.resize(u.size() / 32); s.resize(d.size()); part.resize(size_t(N) * K); std::atomic<bool> ok{true};
        std::vector<int> first(M + 1, N); for (int i = N - 1; i >= 0; i--) first[uses[i].expert] = i; for (int e = M - 1; e >= 0; e--) if (first[e] == N) first[e] = first[e + 1];
        pool.run(M * P, [&](int j) { const int e = j / P, a = j % P * PART, n = first[e + 1] - first[e]; if (n <= 0) return; Act in[8]; float* to[8]; for (int i = 0; i < n; i++) { in[i] = x[uses[first[e] + i].token]; to[i] = &u[size_t(first[e] + i) * FF]; } if (!gate_rows(ex[e].gu, ex[e].up, ex[e].card_gu, K, a, a + PART, in, n, to)) ok = false;
            for (int i = 0; i < n; i++) { const size_t o = size_t(first[e] + i) * FF + a; capped_square(&u[o], &h[o], PART); to_int8(&h[o], PART, 128, &q[o], &d[o / 32], &s[o / 32]); } });
        pool.run(N * D, [&](int j) { const int i = j / D, a = j % D * ROWS; const size_t o = size_t(i) * FF; const Expert& e = ex[uses[i].expert]; if (!down_rows(e.dn, e.down, e.card_dn, FF, a, a + ROWS, Act{&q[o], &d[o / 32], &s[o / 32]}, &part[size_t(i) * K])) ok = false; });
        for (int i = 0; i < N; i++) add_scaled(&part[size_t(i) * K], uses[i].share, y + size_t(uses[i].token) * K, K); (void)T; return ok;
    }
};
// The same for experts of 2048 x 512 in the card's own layout for K-quants (dense_formats.hpp). x: the card's int8 input, as it is.
inline bool lane_type(uint32_t t) { return (t >= 12 && t <= 14) || t == 23; }
class LaneExperts {
    static constexpr int K = 2048, FF = 512; std::vector<float> g, u, h, d, s, ld; std::vector<int8_t> q; std::vector<uint32_t> lq, ls;
public:
    // K values quantized with a scale for every 32 (q, d) into the order of the card's lanes.
    template <int N> static void to_lanes(const int8_t* q, const float* d, uint32_t* oq, float* od, uint32_t* os) {
        constexpr int I = N / 512; for (int b = 0; b < N / 32; b++) { const int lane = b / I, i = b % I; const int8_t* p = q + b * 32; for (int k = 0; k < 8; k++) std::memcpy(oq + (i * 8 + k) * 16 + lane, p + k * 4, 4); od[i * 16 + lane] = d[b];
            int a = 0, z = 0; for (int k = 0; k < 16; k++) { a += p[k]; z += p[16 + k]; } os[i * 16 + lane] = uint32_t(a & 0xFFFF) | uint32_t(z) << 16; }
    }
    bool run(Pool& pool, const std::vector<Expert>& ex, const std::vector<Use>& uses, const Lanes* x, int T, float* y) {
        const int N = int(uses.size()), M = int(ex.size()); if (!N) return true; constexpr int PART = 128, P = FF / PART, ROWS = 128, D = K / ROWS; std::atomic<bool> ok{true};
        g.resize(size_t(N) * FF); u.resize(g.size()); h.resize(g.size()); q.resize(g.size()); d.resize(g.size() / 32); s.resize(d.size()); lq.resize(g.size() / 4); ld.resize(d.size()); ls.resize(d.size());
        std::vector<int> first(M + 1, N); for (int i = N - 1; i >= 0; i--) first[uses[i].expert] = i; for (int e = M - 1; e >= 0; e--) if (first[e] == N) first[e] = first[e + 1];
        pool.run(M * 2 * P, [&](int j) { const int e = j / (2 * P), side = j / P % 2, a = j % P * PART, n = std::min(first[e + 1] - first[e], 8); if (n <= 0) return; Lanes in[8]; float* to[8]; for (int i = 0; i < n; i++) { in[i] = x[uses[first[e] + i].token]; to[i] = (side ? &u[0] : &g[0]) + size_t(first[e] + i) * FF; } if (!lane_rows<K>(ex[e].gu, side ? ex[e].up : ex[e].gate, a, a + PART, in, n, to)) ok = false; });
        for (int i = 0; i < N; i++) { const size_t o = size_t(i) * FF; silu_mul(&g[o], &u[o], &h[o], FF); to_int8(&h[o], FF, 32, &q[o], &d[o / 32], &s[o / 32]); to_lanes<FF>(&q[o], &d[o / 32], &lq[o / 4], &ld[o / 32], &ls[o / 32]); }
        pool.run(T * D, [&](int j) { const int t = j / D, a = j % D * ROWS; alignas(32) float out[K]; float* to = out; for (int i = 0; i < N; i++) if (uses[i].token == t) { const size_t o = size_t(i) * FF; const Lanes in{reinterpret_cast<const uint8_t*>(&lq[o / 4]), &ld[o / 32], &ls[o / 32]}; const Expert& e = ex[uses[i].expert]; if (!lane_rows<FF>(e.dn, e.down, a, a + ROWS, &in, 1, &to)) { ok = false; return; } add_scaled(out + a, uses[i].share, y + size_t(t) * K + a, ROWS); } });
        return ok;
    }
};
} // namespace b4a::cpu
