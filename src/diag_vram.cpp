// How much VRAM does Windows really let us keep? Fills VRAM in chunks, then times reads from each chunk.
// A chunk that Windows moved to system RAM still works, but reads at PCIe speed.
// Usage: diag_vram [reserve_mib=1024]
#include "arena.hpp"
#include <chrono>
#include <cstdlib>
#ifdef _WIN32
#define NOMINMAX
#include <dxgi1_4.h>
#pragma comment(lib, "dxgi.lib")
#endif
using namespace b4a; static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
static void dxgi(const char* when) {
#ifdef _WIN32
    IDXGIFactory4* f = nullptr; if (FAILED(CreateDXGIFactory1(__uuidof(IDXGIFactory4), (void**)&f))) return; IDXGIAdapter1* a = nullptr;
    for (UINT i = 0; f->EnumAdapters1(i, &a) == S_OK; i++) { DXGI_ADAPTER_DESC1 d; a->GetDesc1(&d); IDXGIAdapter3* a3 = nullptr;
        if (d.VendorId == 0x8086 && d.DedicatedVideoMemory > 4 * GiB && SUCCEEDED(a->QueryInterface(__uuidof(IDXGIAdapter3), (void**)&a3))) { DXGI_QUERY_VIDEO_MEMORY_INFO m{}; a3->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &m); printf("  [windows] %s: budget for this process %.2f GiB, in use %.2f GiB\n", when, gib(m.Budget), gib(m.CurrentUsage)); a3->Release(); } a->Release(); }
    f->Release();
#endif
}
int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); uint64_t reserve = (argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 1024) * MiB; if (reserve < 512 * MiB) { printf("refusing a reserve under 512 MiB\n"); return 1; }
    sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    sycl::queue q(dev, sycl::property::queue::in_order{}); auto* out = sycl::malloc_device<uint32_t>(65536, q);
    for (uint64_t chunk : {1024 * MiB, 512 * MiB, 256 * MiB, 128 * MiB}) {
        uint64_t start = free_vram(q), want = start - reserve, got = 0; std::vector<std::pair<uint32_t*, uint64_t>> v; printf("chunks of %llu MiB, %.2f GiB free, asking for %.2f GiB\n", (unsigned long long)(chunk / MiB), gib(start), gib(want)); dxgi("before");
        while (want - got >= 64 * MiB) { uint64_t n = std::min(chunk, want - got); auto* p = (uint32_t*)sycl::aligned_alloc_device(4096, n, q); if (!p) { printf("  driver refused at %.2f GiB\n", gib(got)); break; } q.memset(p, 1, n).wait(); v.push_back({p, n}); got += n; }
        uint64_t left = free_vram(q), slow = 0; dxgi("after"); int ns = 0;
        for (int pass = 0; pass < 2; pass++) { slow = 0; ns = 0; for (auto& [p0, n] : v) { auto* p = p0; size_t per = n / 4 / 65536; double best = 1e9;
            for (int r = 0; r < 3; r++) { double t = now(); q.parallel_for(sycl::nd_range<1>(65536, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); size_t g = it.get_global_linear_id() / 16; uint32_t s = 0; const uint32_t* b = p + g * per * 16;
                for (size_t i = 0; i + 8 <= per; i += 8) { auto x = sg.load<8>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(b + i * 16)); for (int k = 0; k < 8; k++) s += x[k]; } out[it.get_global_linear_id()] = s; }).wait(); best = std::min(best, now() - t); }
            if (n / best / 1e9 < 60) { slow += n; ns++; } } }
        printf("  allocated %.2f GiB, free VRAM now %.2f GiB (expected %.2f) -> %d of %zu chunks (%.2f GiB) are really in system RAM\n", gib(got), gib(left), gib(start - got), ns, v.size(), gib(slow));
        for (auto& [p, n] : v) sycl::free(p, q); q.wait();
    }
    sycl::free(out, q); return 0;
}
