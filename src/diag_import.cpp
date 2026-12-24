// Can the GPU copy from more system RAM than Windows lets it pin? A plain q.memcpy takes any pointer: the driver makes only what the copy touches available for it.
// Announcing the memory first (prepare_for_device_copy, 5th argument 1) crashed inside the driver on the A770M, and is not needed.
// Pinned memory cannot do this: a kernel that follows pointers makes the driver keep ALL of it at hand, and 32 GiB reset the A770M's driver (diag_host).
// Usage: diag_import [GiB pinned, 4] [most GiB of ordinary RAM, 4] [GiB of RAM to leave free, 8] [a model file, whose pages are copied from as well] [1: announce]. After every 2 GiB more: a kernel that follows pointers into the pinned part, then copies of
// 1.9 MB (an expert) from all over the ordinary part, checked. Stops at the first error.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <thread>
#include <vector>
#include <sycl/sycl.hpp>
#define NOMINMAX
#include <windows.h>
static double free_gib(bool commit) { MEMORYSTATUSEX s{}; s.dwLength = sizeof s; GlobalMemoryStatusEx(&s); return double(commit ? s.ullAvailPageFile : s.ullAvailPhys) / (1ull << 30); }
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const int pinned = argc > 1 ? std::atoi(argv[1]) : 4, most = argc > 2 ? std::atoi(argv[2]) : 4; const double leave = argc > 3 ? std::atof(argv[3]) : 8; constexpr size_t G = size_t(1) << 30, PIECE = size_t(1900) << 10, WORDS = PIECE / 4; constexpr int N = 256;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}); std::mt19937_64 rng(1); auto word = [](size_t block, size_t i) { return uint32_t(i * 2654435761u + block * 977 + 1); };
    printf("%s, %.1f GiB of RAM free\n", q.get_device().get_info<sycl::info::device::name>().c_str(), free_gib(false));
    std::vector<uint32_t*> pins, plain; auto* to = sycl::malloc_device<uint32_t>(WORDS * N, q); auto** table = sycl::malloc_device<uint32_t*>(64, q); auto* sum = sycl::malloc_shared<uint32_t>(1, q); if (!to || !table || !sum) return 2;
    auto fill = [&](uint32_t* p, size_t block) { std::vector<std::thread> t; for (int k = 0; k < 8; k++) t.emplace_back([=] { for (size_t i = G / 32 * k; i < G / 32 * (k + 1); i++) p[i] = word(block, i); }); for (auto& x : t) x.join(); };
    try {
        for (int i = 0; i < pinned; i++) { auto* p = sycl::aligned_alloc_host<uint32_t>(4096, G / 4, q); if (!p) { printf("could pin only %d GiB\n", i); break; } fill(p, 1000 + i); pins.push_back(p); }
        q.memcpy(table, pins.data(), pins.size() * 8).wait_and_throw(); const size_t blocks = pins.size();
        auto follow = [&] { if (!blocks) return true; *sum = 0; q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> id) { const size_t i = id * 4099 % (G / 4); sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*sum) += table[id % blocks][i]; }).wait_and_throw(); uint32_t want = 0; for (size_t id = 0; id < 4096; id++) want += word(1000 + id % blocks, id * 4099 % (G / 4)); return *sum == want; };
        auto copies = [&](const std::vector<uint32_t*>& from, size_t first, const char* what) {
            if (from.empty()) return; std::vector<std::pair<size_t, size_t>> at(N); for (auto& [b, i] : at) b = rng() % from.size(), i = rng() % ((G - PIECE) / 4096) * 1024; q.fill(to, 0u, WORDS * N).wait_and_throw(); const double t0 = secs(); for (int k = 0; k < N; k++) q.memcpy(to + k * WORDS, from[at[k].first] + at[k].second, PIECE); const double given = secs() - t0; q.wait_and_throw(); const double t = secs() - t0;
            std::vector<uint32_t> back(WORDS); int wrong = 0; for (int k = 0; k < N; k += 8) { q.memcpy(back.data(), to + k * WORDS, PIECE).wait_and_throw(); for (size_t i = 0; i < WORDS; i++) if (back[i] != word(first + at[k].first, at[k].second + i)) { wrong++; break; } }
            printf("    %-22s %5.1f GB/s, the CPU busy for %3.0f%% of it, %d of %d pieces wrong\n", what, N * double(PIECE) / 1e9 / t, given / t * 100, wrong, N / 8); fflush(stdout); };
        printf("%zu GiB pinned, pointers followed: %s\n", blocks, follow() ? "ok" : "WRONG"); copies(pins, 1000, "from pinned RAM"); if (free_gib(false) > leave + 1) { auto* p = static_cast<uint32_t*>(VirtualAlloc(nullptr, G, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); if (p) { fill(p, 0); copies({p}, 0, "from ordinary RAM"); VirtualFree(p, 0, MEM_RELEASE); } }
        if (argc > 4 && *argv[4]) { HANDLE f = CreateFileA(argv[4], GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, 0, nullptr), m = f == INVALID_HANDLE_VALUE ? nullptr : CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr); const auto* p = m ? static_cast<const uint8_t*>(MapViewOfFile(m, FILE_MAP_READ, 0, G, G)) : nullptr;
            if (!p) printf("    cannot map the file\n"); else { uint32_t x = 0; for (size_t i = 0; i < G; i += 4096) x += p[i]; *sum = x; const double t0 = secs(); for (int k = 0; k < N; k++) q.memcpy(to + k * WORDS, p + k * PIECE, PIECE); q.wait_and_throw(); const double t = secs() - t0; std::vector<uint8_t> back(PIECE); int wrong = 0; for (int k = 0; k < N; k += 8) { q.memcpy(back.data(), to + k * WORDS, PIECE).wait_and_throw(); wrong += std::memcmp(back.data(), p + k * PIECE, PIECE) != 0; } printf("    from pages of a file   %5.1f GB/s, %d of %d pieces wrong\n", N * double(PIECE) / 1e9 / t, wrong, N / 8); fflush(stdout); } }
        while (int(plain.size()) < most) {
            for (int k = 0; k < 2; k++) { if (free_gib(false) < leave + 1 || free_gib(true) < 5) { printf("stopped: %.1f GiB of RAM free, %.1f may still be asked for\n", free_gib(false), free_gib(true)); return 0; }
                auto* p = static_cast<uint32_t*>(VirtualAlloc(nullptr, G, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); if (!p) { printf("Windows gives no more memory\n"); return 0; } fill(p, plain.size()); if (argc > 5 && *argv[5] == '1') sycl::ext::oneapi::experimental::prepare_for_device_copy(p, G, q); plain.push_back(p); }
            printf("%zu GiB pinned and %zu ordinary (%.1f free): pointers followed", blocks, plain.size(), free_gib(false)); fflush(stdout); printf(" %s\n", follow() ? "ok" : "WRONG"); copies(plain, 0, "from ordinary RAM"); copies(pins, 1000, "from pinned RAM"); }
    } catch (std::exception& e) { printf("\nstopped: %s\n", e.what()); return 1; }
    return 0;
}
