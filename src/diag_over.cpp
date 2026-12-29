// How much VRAM Windows really lets one program keep: takes it in pieces of 32 MiB, step by step, and times a kernel that reads all of it, over and over. Usage: diag_over FROM TO STEP (GiB)
#include "arena.hpp"
#include <chrono>
using namespace b4a;
int main(int argc, char** argv) {
    const double from = argc > 1 ? atof(argv[1]) : 12.5, to = argc > 2 ? atof(argv[2]) : 14.5, step = argc > 3 ? atof(argv[3]) : 0.25; sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}}; const auto c = q.get_context(); const auto d = q.get_device();
    const uint64_t P = 32 * MiB, room = 15 * GiB, start = free_vram(q), was = windows_view().used; const auto at = vm::reserve_virtual_mem(room, c); std::vector<vm::physical_mem> pieces; auto* sum = sycl::malloc_device<uint64_t>(1, q);
    printf("%s: %.2f GiB free, Windows' limit for a program %.2f GiB\n", d.get_info<sycl::info::device::name>().c_str(), gib(start), gib(windows_view().budget));
    for (double g = from; g <= to + 0.001; g += step) {
        const size_t n = size_t(g * 32); while (pieces.size() < n) { pieces.emplace_back(d, c, P); pieces.back().map(at + (pieces.size() - 1) * P, P, vm::address_access_mode::read_write); } auto* p = reinterpret_cast<uint64_t*>(at); q.memset(p, 1, n * P).wait_and_throw();
        double best = 1e9, worst = 0, all = 0; const int R = 12; for (int r = 0; r < R; r++) { const auto t = std::chrono::steady_clock::now(); q.parallel_for(sycl::nd_range<1>(n * P / 128, 256), [=](sycl::nd_item<1> i) { auto s = i.get_sub_group(); uint64_t v = 0; for (int k = 0; k < 16; k += 4) v += p[i.get_global_id(0) * 16 + k]; if (v == 12345) sum[0] = v; }).wait_and_throw(); const double x = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); if (r) { best = std::min(best, x); worst = std::max(worst, x); all += x; } }
        const uint64_t f = free_vram(q), now = windows_view().used - was, want = n * P; printf("%5.2f GiB: %6.1f ms on average (%.1f to %.1f), %5.0f GB/s | card says %.2f free, %.2f more than there should be | Windows counts %.2f missing\n", gib(want), all / (R - 1) * 1e3, best * 1e3, worst * 1e3, want / (all / (R - 1)) / 1e9, gib(f), std::max(0.0, gib(f) - (gib(start) - gib(want))), std::max(0.0, gib(want) - gib(now))); fflush(stdout); }
    for (size_t i = 0; i < pieces.size(); i++) vm::unmap(reinterpret_cast<void*>(at + i * P), P, c); vm::free_virtual_mem(at, room, c); sycl::free(sum, q);
}
