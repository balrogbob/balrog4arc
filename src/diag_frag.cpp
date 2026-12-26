// Windows moves some of our allocations to system RAM although enough VRAM is free, when that is in pieces. What helps? Blocks of several sizes, then giving
// back the blocks that were moved and asking again in smaller ones, and the driver's zeContextMakeMemoryResident.   diag_frag [reserve_mib=1024]
#include "arena.hpp"
#include <chrono>
#define NOMINMAX
#include <windows.h>
using namespace b4a; static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
using Resident = unsigned (*)(void*, void*, void*, size_t);  // zeContextMakeMemoryResident
struct B { uint32_t* p; uint64_t n; bool slow = false; };
int main(int c, char** a) {
    setvbuf(stdout, nullptr, _IONBF, 0); const uint64_t reserve = (c > 1 ? strtoull(a[1], nullptr, 10) : 1024) * MiB; if (reserve < 768 * MiB) return 1; sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    sycl::queue q(dev, sycl::property::queue::in_order{}); auto* out = sycl::malloc_device<uint32_t>(65536, q); auto zc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(q.get_context()); auto zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
    const auto make = reinterpret_cast<Resident>(reinterpret_cast<void*>(GetProcAddress(LoadLibraryA("ze_loader.dll"), "zeContextMakeMemoryResident"))); auto look = [&](std::vector<B>& v) { double got = 0; for (int pass = 0; pass < 2; pass++) { got = 0; for (auto& b : v) { auto* p = b.p; const size_t per = b.n / 4 / 65536; double best = 1e9; for (int r = 0; r < 3; r++) { const double t = now(); q.parallel_for(sycl::range<1>(65536), [=](sycl::id<1> i) { uint32_t s = 0; for (size_t k = 0; k < per; k++) s += p[i + k * 65536]; out[i] = s; }).wait(); best = std::min(best, now() - t); } b.slow = b.n / best < 30e9; if (b.slow) got += gib(b.n); } } return got; };
    auto fill = [&](std::vector<B>& v, uint64_t want, uint64_t chunk) { while (want >= 16 * MiB) { const uint64_t n = std::min(chunk, want); auto* p = static_cast<uint32_t*>(sycl::aligned_alloc_device(4096, n, q)); if (!p) break; q.memset(p, 1, n).wait(); v.push_back({p, n}); want -= n; } };
    for (uint64_t chunk : {256 * MiB, 64 * MiB, 32 * MiB}) { std::vector<B> v; const uint64_t fr = free_vram(q); fill(v, fr - reserve, chunk); const double slow = look(v); printf("%.2f GiB free, blocks of %d MiB for %.2f: free now %.2f, slow %.2f GiB\n", gib(fr), int(chunk / MiB), gib(fr - reserve), gib(free_vram(q)), slow);
        if (chunk == 256 * MiB) { for (auto& b : v) if (b.slow) { const auto r = make(zc, zd, b.p, b.n); if (r) printf("  resident: error %x\n", unsigned(r)); } printf("  after zeContextMakeMemoryResident: free %.2f, slow %.2f GiB\n", gib(free_vram(q)), look(v)); }
        for (uint64_t part : {64 * MiB, 32 * MiB, 16 * MiB}) { if (part >= chunk) continue; uint64_t back = 0; std::vector<B> keep; for (auto& b : v) if (b.slow) { back += b.n; sycl::free(b.p, q); } else keep.push_back(b); if (!back) break; v = keep; fill(v, back, part); printf("  the slow ones again in blocks of %d MiB: free %.2f, slow %.2f GiB\n", int(part / MiB), gib(free_vram(q)), look(v)); }
        for (auto& b : v) sycl::free(b.p, q); q.wait(); }
}
