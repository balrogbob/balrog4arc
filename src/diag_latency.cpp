// Where does a short kernel's time go? Chains 80 dependent kernels, as 40 MoE layers do.
#include "kernels_moe.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
namespace ex = sycl::ext::oneapi::experimental;
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
// MODE 0: launch only. 1: + x. 2: + pointer chase. 3: + read gate and up rows serially. 4: same rows, prefetched first. 5: all loads issued up front.
template <int MODE> sycl::event k(sycl::queue& q, const uint8_t* const* P, const int* ids, ActQ8 x, uint32_t* out) {
    return q.parallel_for(sycl::nd_range<1>(8 * 512 * 16, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); int ln = sg.get_local_linear_id(), r = sg.get_group_linear_id(), wg = it.get_group_linear_id(); uint32_t a = 1;
        if constexpr (MODE >= 1) for (int i = 0; i < 4; i++) { auto v = blk<uint32_t, 8>(sg, x.q + i * 128); for (int j = 0; j < 8; j++) a ^= v[j]; }
        if constexpr (MODE >= 2) {
            const uint8_t* p = P[ids[wg >> 4]] + size_t((wg & 15) * 32 + r) * 880; const uint8_t* u = p + 512 * 880; a ^= uint32_t(uintptr_t(p));
            if constexpr (MODE == 4) { ex::prefetch((void*)(p + ln * 55), 1, ex::properties{ex::prefetch_hint_L1}); ex::prefetch((void*)(u + ln * 55), 1, ex::properties{ex::prefetch_hint_L1}); }
            if constexpr (MODE == 3 || MODE == 4) for (const uint8_t* z : {p, u}) for (int i = 0; i < 4; i++) { auto v = blk<uint32_t, 2>(sg, (const uint32_t*)z + i * 48); uint32_t s = blk1(sg, (const uint32_t*)z + i * 48 + 32); a = (a * 31) ^ v[0] ^ v[1] ^ s; a = sycl::group_broadcast(sg, a, i) + a; }
            if constexpr (MODE == 5) {
                auto v = blk<uint32_t, 8>(sg, (const uint32_t*)p); auto w = blk<uint32_t, 4>(sg, (const uint32_t*)p + 128);
                auto v2 = blk<uint32_t, 8>(sg, (const uint32_t*)u); auto w2 = blk<uint32_t, 4>(sg, (const uint32_t*)u + 128);
                for (int j = 0; j < 8; j++) a ^= v[j] ^ v2[j]; for (int j = 0; j < 4; j++) a ^= w[j] ^ w2[j]; }
        }
        a = sycl::reduce_over_group(sg, a, sycl::bit_xor<uint32_t>()); if (ln == 0) out[it.get_global_linear_id() >> 4] = a;
    });
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0); sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    std::mt19937 rng(1); const size_t B = 1351680;
    for (int small = 0; small < 2; small++) {
        sycl::queue q(dev, sycl::property::queue::in_order{}); size_t n = (small ? 64 : 2048) * B; auto* pool = sycl::malloc_device<uint8_t>(n, q); if (!pool) { printf("alloc failed\n"); return 1; }
        { auto* w = (uint32_t*)pool; q.parallel_for(sycl::range<1>(n / 4), [=](sycl::id<1> i) { w[i] = uint32_t(i[0]) * 2654435761u; }).wait(); }
        std::vector<const uint8_t*> pv(256 * 80); for (auto& p : pv) p = pool + (rng() % (n / B)) * B; std::vector<int> iv(640); for (auto& v : iv) v = rng() % 256;
        auto* P = sycl::malloc_device<const uint8_t*>(pv.size(), q); auto* I = sycl::malloc_device<int>(640, q); q.copy(pv.data(), P, pv.size()); q.copy(iv.data(), I, 640);
        ActQ8 X{sycl::malloc_device<uint32_t>(512, q), nullptr}; q.fill(X.q, 3u, 512); auto* O = sycl::malloc_device<uint32_t>(4096, q); q.wait();
        auto t = [&](const char* name, auto f) { std::vector<double> v; for (int r = 0; r < 60; r++) { double a = now(); for (int l = 0; l < 80; l++) f(l); q.wait(); v.push_back(now() - a); } std::sort(v.begin(), v.end()); printf("%-34s %5.1f us per kernel\n", name, v[30] / 80 * 1e6); };
        printf("pool %s\n", small ? "82 MiB" : "2.6 GiB");
        t("0 launch 4096 threads", [&](int l) { k<0>(q, P + 256 * l, I + 8 * l, X, O); }); t("1 + read x", [&](int l) { k<1>(q, P + 256 * l, I + 8 * l, X, O); });
        t("2 + expert pointer chase", [&](int l) { k<2>(q, P + 256 * l, I + 8 * l, X, O); }); t("3 + read rows, one at a time", [&](int l) { k<3>(q, P + 256 * l, I + 8 * l, X, O); });
        t("4 + same, prefetched", [&](int l) { k<4>(q, P + 256 * l, I + 8 * l, X, O); }); t("5 + all loads up front", [&](int l) { k<5>(q, P + 256 * l, I + 8 * l, X, O); });
        sycl::free(pool, q);
    }
}
