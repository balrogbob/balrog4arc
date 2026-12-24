// Do kernels see what a copy has just put into VRAM, when they had the old data in their cache? With a separate copy queue they sometimes did not (results-flash-next).
// Usage: diag_stale [seconds for each way, 6]. Try it with UR_L0_USE_COPY_ENGINE=0 and =1, too.
#include <chrono>
#include <cstdio>
#include <vector>
#include "loader.hpp"
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) {
    const double most = argc > 1 ? std::atof(argv[1]) : 6; constexpr size_t PIECE = size_t(1024) << 10, WORDS = PIECE / 4; constexpr int KINDS = 24, N = 8; sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}), cq(q.get_context(), q.get_device(), sycl::property::queue::in_order{});
    auto* ram = static_cast<uint32_t*>(VirtualAlloc(nullptr, KINDS * PIECE, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE)); auto* pin = sycl::aligned_alloc_host<uint32_t>(4096, KINDS * WORDS, q); auto* to = sycl::aligned_alloc_device<uint32_t>(4096, N * WORDS, q); auto* bad = sycl::malloc_device<uint32_t>(1, q); auto word = [](uint32_t kind, uint32_t i) { return (kind + 1) * 0x01000193u + i; };
    for (int k = 0; k < KINDS; k++) for (size_t i = 0; i < WORDS; i++) ram[k * WORDS + i] = pin[k * WORDS + i] = word(k, uint32_t(i));
    static const char* const NAME[] = {"copy queue, ordinary RAM", "copy queue, pinned RAM", "main queue, ordinary RAM", "main queue, pinned RAM", "kernel, pinned RAM"}; int any = 0;
    for (int way = 0; way < 5; way++) { uint64_t copies = 0, wrong = 0, words = 0; uint32_t turn = 0; const double end = secs() + most; while (secs() < end) { q.fill(bad, 0u, 1); constexpr int LAPS = 64; for (int lap = 0; lap < LAPS; lap++, turn++) { const int at = turn % N; const uint32_t kind = turn * 7 % KINDS; uint32_t *d = to + at * WORDS; const uint32_t *s = (way == 0 || way == 2 ? ram : pin) + kind * WORDS;
                // The same place is read before and after, so that its old data are in the cache. Kernels are launched without waiting, as in the engines.
                auto look = [&](bool count) { q.parallel_for(sycl::nd_range<1>(WORDS / 16, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_group_linear_id() * 16 + sg.get_group_linear_id(); uint32_t miss = 0; for (int r = 0; r < 16; r++) { const size_t i = (g * 16 + r) * 16; const uint32_t v = sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(d + i)); miss += v != (kind + 1) * 0x01000193u + uint32_t(i) + uint32_t(sg.get_local_linear_id()); }
                        if (count ? miss : miss == 0xffffffffu) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*bad) += miss; }); };
                look(false); if (way < 2) { q.ext_oneapi_submit_barrier(); auto last = q.ext_oneapi_submit_barrier(); auto e = cq.memcpy(d, s, PIECE, last); q.ext_oneapi_submit_barrier({e}); } else if (way < 4) q.memcpy(d, s, PIECE); else copy_in(q, reinterpret_cast<uint8_t*>(d), reinterpret_cast<const uint8_t*>(s), PIECE); look(true); copies++; }
            uint32_t b = 0; q.memcpy(&b, bad, 4).wait_and_throw(); wrong += b != 0; words += b; }
        any |= way >= 2 && wrong; printf("%-26s %8llu copies, %llu of %llu rounds with old data (%llu words)\n", NAME[way], (unsigned long long)copies, (unsigned long long)wrong, (unsigned long long)copies / 64, (unsigned long long)words); fflush(stdout); }
    return any;
}
