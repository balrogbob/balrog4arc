// How fast can the CPU read RAM, and how fast does it compute a matrix that lies there? This is the limit for layers that run on the CPU. Needs no GPU.
#include "mixed_format.hpp"
#include "cpu_kernels.hpp"
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const size_t GB = size_t(argc > 1 ? std::atoi(argv[1]) : 2) << 30; std::vector<uint64_t> big(GB / 8); { std::vector<std::thread> t; for (int k = 0; k < 8; k++) t.emplace_back([&, k] { std::mt19937_64 r(k); for (size_t i = big.size() * k / 8; i < big.size() * (k + 1) / 8; i++) big[i] = r(); }); for (auto& x : t) x.join(); }
    // From the first thread's start to the last one's end, measured by the threads: with all cores busy, a stopwatch in another thread starts late.
    auto timed = [&](int n, auto f) { std::barrier go(n); std::vector<std::thread> t; std::vector<double> a(n), b(n); for (int k = 0; k < n; k++) t.emplace_back([&, k] { go.arrive_and_wait(); a[k] = secs(); f(k, n); b[k] = secs(); }); for (auto& x : t) x.join(); return *std::max_element(b.begin(), b.end()) - *std::min_element(a.begin(), a.end()); };
    std::atomic<uint64_t> sink{0}; printf("%.0f GB of data\n", GB / 1e9);
    for (int n : {1, 4, 6, 8, 14, 20}) { double best = 0; for (int r = 0; r < 3; r++) best = std::max(best, GB / 1e9 / timed(n, [&](int k, int n) { uint64_t s = 0; for (size_t i = big.size() / 8 * k / n * 8, e = big.size() / 8 * (k + 1) / n * 8; i < e; i += 8) s += big[i] ^ big[i + 4]; sink += s; })); printf("reading, %2d threads: %6.1f GB/s\n", n, best); }
    // a matrix of 5120 columns, as large as the data, one token and then eight
    for (uint32_t type : {12u, 14u, 8u}) { const int K = 5120; const size_t rb = cpu::packed_row(type, K); const int N = int(GB / rb) / 64 * 64; const auto* w = reinterpret_cast<const uint8_t*>(big.data()); const int span = cpu::scale_span(type); std::vector<float> x(size_t(8) * K), d(8 * K / 32), s(d.size()); std::vector<int8_t> q(x.size()); std::mt19937 r(1); std::normal_distribution<float> nd; for (auto& v : x) v = nd(r);
        cpu::Act a[8]; for (int t = 0; t < 8; t++) { cpu::to_int8(&x[t * K], K, span, &q[t * K], &d[t * K / 32], &s[t * K / 32]); a[t] = {&q[t * K], &d[t * K / 32], &s[t * K / 32]}; } std::vector<float> y(size_t(8) * N);
        for (int T : {1, 8}) for (int n : {6, 8, 14, 20}) { double best = 1e9; for (int rep = 0; rep < 3; rep++) best = std::min(best, timed(n, [&](int k, int n) { float* at[8]; for (int t = 0; t < 8; t++) at[t] = &y[size_t(t) * N]; for (int b = N / 64 * k / n; b < N / 64 * (k + 1) / n; b++) cpu::mul(type, w, K, b * 64, b * 64 + 64, a, T, at); }));
            printf("%s, %d token%s, %2d threads: %6.1f GB/s of weights\n", type == 12 ? "Q4_K" : type == 14 ? "Q6_K" : "Q8_0", T, T > 1 ? "s" : " ", n, double(rb) * N / 1e9 / best); } }
}
