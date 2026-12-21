// How much system RAM can the GPU read, and how fast? Experts that do not fit in VRAM live there.
// On the A770M under Windows 10 with 64 GB, the test through a table of pointers reset the graphics driver at 32 GiB (30 worked). Do not go there again.
// Usage: diag_host [most GiB to pin, 26] [GiB of RAM to leave free, 10] [GiB of VRAM to fill first, 0] [1: pin it all before the GPU reads any]. Grows by 2 GiB at a time and stops at the first refusal.
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <sycl/sycl.hpp>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#endif

static double free_gib() {
#ifdef _WIN32
    MEMORYSTATUSEX s{}; s.dwLength = sizeof s; GlobalMemoryStatusEx(&s); return double(s.ullAvailPhys) / (1ull << 30);
#else
    return 1e9;
#endif
}
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
    const int most = argc > 1 ? std::atoi(argv[1]) : 26; const double leave = argc > 2 ? std::atof(argv[2]) : 10; constexpr size_t STEP = size_t(2) << 30, N = STEP / 64;
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}); std::vector<uint8_t*> all; auto* sum = sycl::malloc_device<uint32_t>(16, q);
    printf("%s, %.1f GiB of RAM free\n", q.get_device().get_info<sycl::info::device::name>().c_str(), free_gib());
    for (int v = argc > 3 ? std::atoi(argv[3]) : 0; v > 0; v--) { auto* p = sycl::malloc_device<uint8_t>(1ull << 30, q); if (!p) { printf("no more VRAM\n"); break; } q.memset(p, 1, 1ull << 30).wait_and_throw(); if (v == 1) printf("%d GiB of VRAM filled\n", std::atoi(argv[3])); }  // freed when the program ends
    // Reads whole blocks with plain loads, 16 lanes of 64 bytes to a work-item group. Returns GiB/s.
    auto read = [&](const uint8_t* p) { const double t = secs(); const auto* w = reinterpret_cast<const uint32_t*>(p);
        q.parallel_for(sycl::nd_range<1>(N / 16 * 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t at = (it.get_global_linear_id() & ~size_t(15)) * 16; uint32_t s = 0;
            for (int i = 0; i < 16; i++) s += sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(w + at + i * 16)); if (s == 0x12345678) sum[0] = s; }).wait_and_throw(); return double(STEP) / (1ull << 30) / (secs() - t); };
    // The same through a table of pointers, as the experts are read: the driver cannot know which blocks a kernel will touch, so all of them must be at hand.
    auto** table = sycl::malloc_device<uint8_t*>(64, q);
    auto through = [&] { q.memcpy(table, all.data(), all.size() * 8).wait_and_throw(); const size_t blocks = all.size(); const double t = secs();
        q.parallel_for(sycl::nd_range<1>(N / 16 * 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() / 16; const auto* w = reinterpret_cast<const uint32_t*>(table[g % blocks]); uint32_t s = 0;
            for (int i = 0; i < 16; i++) s += sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(w + g * 256 + i * 16)); if (s == 0x12345678) sum[0] = s; }).wait_and_throw(); return double(STEP) / (1ull << 30) / (secs() - t); };
    try {
        while (int(all.size()) * 2 < most) {
            if (free_gib() < leave + 2) { printf("stopped: only %.1f GiB of RAM free\n", free_gib()); break; }
            auto* p = sycl::aligned_alloc_host<uint8_t>(4096, STEP, q); if (!p) { printf("refused at %d GiB\n", int(all.size()) * 2 + 2); break; }
            all.push_back(p); std::memset(p, int(all.size()), STEP); if (argc > 4 && std::atoi(argv[4]) && int(all.size()) * 2 < most) continue; const double last = read(p), first = read(all[0]);
            printf("%2d GiB pinned: reading the newest block %.1f GiB/s, the first one %.1f, RAM free %.1f\n", int(all.size()) * 2, last, first, free_gib()); fflush(stdout); printf("   through a table of pointers: %.1f GiB/s\n", through()); fflush(stdout);
        }
    } catch (std::exception& x) { printf("failed at %d GiB: %s\n", int(all.size()) * 2, x.what()); }
    for (auto* p : all) sycl::free(p, q); sycl::free(sum, q); return 0;
}
