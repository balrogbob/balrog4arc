// Does the driver survive VramArenas made of small blocks? Allocates, uploads, runs eager and recorded kernels on pointers inside the blocks, and gives everything back, again and again.
//   diag_stress [seconds=50] [GiB=5]     B4A_PIECE_MIB chooses the size of the blocks (0: ordinary allocations)
#include "arena.hpp"
#include <chrono>
#include <random>
#include <sycl/ext/oneapi/experimental/graph.hpp>
#define NOMINMAX
#include <windows.h>
using namespace b4a; namespace ex = sycl::ext::oneapi::experimental; static int rounds = 0; static const char* stage = "";
static LONG WINAPI crashed(EXCEPTION_POINTERS* x) { printf("CRASH %lx in round %d, %s\n", x->ExceptionRecord->ExceptionCode, rounds, stage); fflush(stdout); TerminateProcess(GetCurrentProcess(), 139); return 0; }
int main(int c, char** a) try {
    SetUnhandledExceptionFilter(crashed); setvbuf(stdout, nullptr, _IONBF, 0); const double most = c > 1 ? atof(a[1]) : 50; const uint64_t total = uint64_t((c > 2 ? atof(a[2]) : 5) * double(GiB)); sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    std::mt19937 rng(std::random_device{}()); const auto t0 = std::chrono::steady_clock::now(); auto secs = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); }; int bad = 0;
    for (; secs() < most; rounds++) { stage = "allocating"; sycl::queue q(dev, sycl::property::queue::in_order{}); std::vector<void*> pins; for (int i = 0; i < int(rng() % 6); i++) pins.push_back(sycl::malloc_host((1 + rng() % 40) * MiB, q)); VramArenas v(q, GiB, total); std::vector<Slot> s; std::vector<uint64_t> n; uint64_t sum = 0;
        while (true) { const uint64_t b = (rng() % 3 ? 1 + rng() % 4000 : 20000 + rng() % 150000) * KiB; if (sum + b > total * 9 / 10) break; auto x = v.try_plan(b); if (!x) break; s.push_back(*x); n.push_back(b); sum += b; } const auto t1 = std::chrono::steady_clock::now(); v.commit(); if (v.missing() > 48 * MiB || !rounds) printf("round %d: %.0f MiB missing, %.2f s to commit; Windows: %.2f used, %.2f planned, %.2f budget\n", rounds, double(v.missing()) / MiB, std::chrono::duration<double>(std::chrono::steady_clock::now() - t1).count(), gib(windows_view().used), gib(v.planned()), gib(windows_view().budget));
        stage = "uploading"; const size_t up = 4 * MiB; auto* h = sycl::malloc_host<uint32_t>(up / 4, q); pins.push_back(h); for (size_t i = 0; i < up / 4; i++) h[i] = uint32_t(i); static const uint64_t cut = std::getenv("CUT") ? std::atoi(std::getenv("CUT")) * MiB : 0;  // CUT=32: no copy crosses from one block into the next
        for (size_t i = 0; i < s.size(); i++) { const uint64_t all = std::min<uint64_t>(up, n[i]); for (uint64_t o = 0; o < all;) { const uint64_t k = cut ? std::min(all - o, cut - (s[i].offset + o) % cut) : all; q.memcpy(v.ptr(s[i]) + o, reinterpret_cast<uint8_t*>(h) + o, k); o += k; } } auto* out = sycl::malloc_device<uint32_t>(4096, q);
        auto pass = [&] { for (size_t i = 0; i + 1 < s.size() && i < 160; i++) { auto *x = reinterpret_cast<uint32_t*>(v.ptr(s[i])), *y = reinterpret_cast<uint32_t*>(v.ptr(s[i + 1])); const uint32_t w = uint32_t(std::min<uint64_t>(std::min(n[i], n[i + 1]), up) / 4096); q.parallel_for(sycl::range<1>(4096), [=](sycl::id<1> k) { uint32_t t = 0; for (uint32_t j = 0; j < w / 4; j++) t += (x[k * (w / 4) + j] != k * (w / 4) + j) + (y[k * (w / 4) + j] != k * (w / 4) + j); out[k] += t; }); } };
        stage = "running"; q.memset(out, 0, 16384); pass(); q.wait_and_throw(); stage = "recording"; { ex::command_graph g{q.get_context(), dev}; g.begin_recording(q); pass(); g.end_recording(q); auto f = g.finalize(); stage = "replaying"; for (int i = 0; i < 6; i++) q.ext_oneapi_graph(f); q.wait_and_throw(); }
        std::vector<uint32_t> o(4096); q.memcpy(o.data(), out, 16384).wait(); for (auto x : o) if (x) { bad++; break; } stage = "giving back"; for (void* p : pins) sycl::free(p, q); sycl::free(out, q); v.release(); }
    printf("%d rounds in %.0f s, blocks of %s MiB, %d with wrong data\n", rounds, secs(), std::getenv("B4A_PIECE_MIB") ? std::getenv("B4A_PIECE_MIB") : "32", bad); return bad != 0;
} catch (std::exception& x) { printf("ERROR in round %d, %s: %s\n", rounds, stage, x.what()); return 1; }
