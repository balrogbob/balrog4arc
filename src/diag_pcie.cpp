// How fast can the GPU read pinned system RAM, and in what way? Experts that do not fit in VRAM are read from there.
// Pins only 2 GiB (the limit on this PC is about 26). Usage: diag_pcie
#include <chrono>
#include <cstdio>
#include <vector>
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
namespace es = sycl::ext::intel::esimd;

static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Each thread reads `per` bytes as loads of B bytes, U of them issued before any is used.
template <int B, int U> double kread(sycl::queue& q, const uint8_t* src, size_t bytes, size_t per, uint32_t* sink, int reps) {
    const size_t threads = bytes / per; double best = 1e9;
    for (int r = 0; r < reps; r++) {
        const double t = secs();
        q.parallel_for(sycl::nd_range<1>((threads + 15) / 16 * 16, 16), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            const size_t me = it.get_global_linear_id(); if (me >= threads) return; const auto* p = reinterpret_cast<const uint32_t*>(src + me * per); es::simd<uint32_t, B / 4> s = 0;
            for (size_t o = 0; o < per / 4; o += U * B / 4) {
                es::simd<uint32_t, B / 4> v[U];
#pragma unroll
                for (int u = 0; u < U; u++) v[u] = es::block_load<uint32_t, B / 4>(p + o + u * B / 4, es::properties{es::alignment<16>});
#pragma unroll
                for (int u = 0; u < U; u++) s ^= v[u];
            }
            if (s[0] == 0x9e3779b9u && s[1] == 1) sink[0] = s[2];
        }).wait_and_throw();
        best = std::min(best, secs() - t);
    }
    return best;
}

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    constexpr size_t BIG = size_t(2) << 30, EXP = 2 << 20;
    auto* host = sycl::malloc_host<uint8_t>(BIG, q); auto* dev = sycl::malloc_device<uint8_t>(64 << 20, q); auto* sink = sycl::malloc_device<uint32_t>(16, q);
    if (!host || !dev) { printf("allocation failed\n"); return 1; }
    for (size_t i = 0; i < BIG; i += 4096) host[i] = uint8_t(i >> 12);
    printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());

    // The copy engine: one 64 MiB copy, and 2 MiB pieces as experts would be copied.
    { double best = 1e9; for (int r = 0; r < 5; r++) { const double t = secs(); q.memcpy(dev, host + (size_t(r) << 26), 64 << 20).wait(); best = std::min(best, secs() - t); } printf("copy 64 MiB at once:            %6.2f GB/s\n", (64 << 20) / best / 1e9); }
    for (int k : {1, 4, 16, 32}) { double best = 1e9; for (int r = 0; r < 5; r++) { const double t = secs(); for (int i = 0; i < k; i++) q.memcpy(dev + size_t(i) * EXP, host + (size_t(r * 32 + i) * EXP), EXP); q.wait(); best = std::min(best, secs() - t); }
        printf("copy %2d pieces of 2 MiB:        %6.2f GB/s, %.0f us\n", k, k * double(EXP) / best / 1e9, best * 1e6); }

    // Kernels streaming 256 MiB (many threads), then a layer's worth: 9 MiB.
    const size_t S = 256 << 20;
    printf("kernel, 256 MiB, bytes per thread / load size / loads in flight:\n");
    auto row = [&](const char* name, double s, size_t bytes) { printf("  %-28s %6.2f GB/s, %7.0f us\n", name, bytes / s / 1e9, s * 1e6); };
    row("4 KiB / 64 B / 1", kread<64, 1>(q, host, S, 4096, sink, 3), S);
    row("4 KiB / 64 B / 4", kread<64, 4>(q, host, S, 4096, sink, 3), S);
    row("4 KiB / 256 B / 1", kread<256, 1>(q, host, S, 4096, sink, 3), S);
    row("4 KiB / 256 B / 4", kread<256, 4>(q, host, S, 4096, sink, 3), S);
    row("16 KiB / 256 B / 4", kread<256, 4>(q, host, S, 16384, sink, 3), S);
    row("1 KiB / 256 B / 4", kread<256, 4>(q, host, S, 1024, sink, 3), S);
    row("512 B / 256 B / 2", kread<256, 2>(q, host, S, 512, sink, 3), S);
    const size_t L = 9 << 20;
    printf("kernel, 9 MiB (one layer's experts in RAM):\n");
    row("4 KiB / 256 B / 4", kread<256, 4>(q, host + S, L, 4096, sink, 5), L);
    row("1 KiB / 256 B / 4", kread<256, 4>(q, host + S, L, 1024, sink, 5), L);
    row("512 B / 256 B / 2", kread<256, 2>(q, host + S, L, 512, sink, 5), L);
    row("4 KiB / 64 B / 1", kread<64, 1>(q, host + S, L, 4096, sink, 5), L);
    { double best = 1e9; for (int r = 0; r < 5; r++) { const double t = secs(); q.memcpy(dev, host + S, L).wait(); best = std::min(best, secs() - t); } row("copy 9 MiB, for comparison", best, L); }
    sycl::free(host, q); sycl::free(dev, q); sycl::free(sink, q);
}
