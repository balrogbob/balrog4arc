// How fast do experts get from ordinary RAM into VRAM? Three ways: the driver takes them from there itself (q.memcpy), or threads put them into pinned RAM first and a kernel fetches
// them from there (loader.hpp's copy_in), all at once or each as soon as it is there. Small amounts as when writing, large ones as when reading a prompt.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include "loader.hpp"
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const size_t PIECE = size_t(argc > 1 ? std::atoi(argv[1]) : 1900) << 10; constexpr size_t G = size_t(1) << 30; const size_t gib = argc > 2 ? std::atoi(argv[2]) : 2; sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}), cq(q.get_context(), q.get_device(), sycl::property::queue::in_order{}); constexpr int MOST = 96; std::mt19937_64 rng(3);
    auto* ram = static_cast<uint8_t*>(VirtualAlloc(nullptr, gib * G, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); auto* port = sycl::aligned_alloc_host<uint8_t>(4096, MOST * PIECE, q); auto* to = sycl::aligned_alloc_device<uint8_t>(4096, MOST * PIECE, q); if (!ram || !port || !to) return 2;
    parallel_for(16, [&](int k) { auto* p = reinterpret_cast<uint64_t*>(ram); for (size_t i = gib * G / 128 * k; i < gib * G / 128 * (k + 1); i++) p[i] = i * 0x9E3779B97F4A7C15ull; }, 8); std::memset(port, 1, MOST * PIECE);
    printf("pieces of %zu KB | GB/s, and how long the CPU is held\n", PIECE >> 10);
    for (int n : {1, 4, 16, 96}) { const int rounds = n < 16 ? 24 : 8; double t[4] = {}, h[4] = {}; int wrong[4] = {}; for (int r = 0; r < rounds; r++) for (int w0 = 0; w0 < 4; w0++) { const int way = (w0 + r) % 4; std::vector<const uint8_t*> from(n); for (auto& p : from) p = ram + rng() % ((gib * G - PIECE) / 64) * 64; q.wait(); const double a = secs();
            if (way == 0) for (int i = 0; i < n; i++) q.memcpy(to + i * PIECE, from[i], PIECE); else if (way == 3) for (int i = 0; i < n; i++) cq.memcpy(to + i * PIECE, from[i], PIECE);
            else if (way == 1) { parallel_for(n, [&](int i) { std::memcpy(port + i * PIECE, from[i], PIECE); }, 8); for (int i = 0; i < n; i++) copy_in(q, to + i * PIECE, port + i * PIECE, PIECE); }
            else { std::vector<std::atomic<bool>> here(n); std::thread go([&] { parallel_for(n, [&](int i) { std::memcpy(port + i * PIECE, from[i], PIECE); here[i] = true; }, 8); }); for (int i = 0; i < n; i++) { while (!here[i]) _mm_pause(); copy_in(q, to + i * PIECE, port + i * PIECE, PIECE); q.ext_oneapi_prod(); } go.join(); }
            const double b = secs(); q.wait(); cq.wait(); if (r) t[way] += secs() - a, h[way] += b - a; if (r % 4 == 1) { std::vector<uint8_t> x(PIECE); const int i = int(rng() % n); q.memcpy(x.data(), to + i * PIECE, PIECE).wait(); wrong[way] += std::memcmp(x.data(), from[i], PIECE) != 0; } }
        static const char* const NAME[] = {"driver, main queue", "staged, all at once", "staged, one by one", "driver, copy queue"}; for (int w : {0, 3, 1, 2}) printf("%3d at a time, %-20s %5.1f GB/s  CPU held %6.2f of %6.2f ms%s\n", n, NAME[w], double(n) * PIECE * (rounds - 1) / 1e9 / t[w], h[w] * 1e3 / (rounds - 1), t[w] * 1e3 / (rounds - 1), wrong[w] ? "  WRONG DATA" : ""); }
}
