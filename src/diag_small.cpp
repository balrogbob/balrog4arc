// Why do small real kernels cost ~18 us when an empty one costs ~4? Changes one thing at a time.
#include "kernels_dense.hpp"
#include <sycl/ext/oneapi/experimental/graph.hpp>
#include <chrono>
#include <cstdio>
#include <functional>
using namespace b4a; namespace ex = sycl::ext::oneapi::experimental;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count() * 1e6; }
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    auto suite = [&](const char* title, sycl::queue q, size_t pool_bytes) {
        uint8_t* pool = pool_bytes ? sycl::malloc_device<uint8_t>(pool_bytes, q) : nullptr; if (pool) q.memset(pool, 1, pool_bytes).wait();
        auto* x = sycl::malloc_device<float>(8192, q); auto* y = sycl::malloc_device<float>(16384, q); auto* w = sycl::malloc_device<uint8_t>(16 << 20, q); auto* tab = sycl::malloc_device<uint16_t>(256, q); q.fill(x, 0.5f, 8192); q.memset(w, 1, 16 << 20); q.memset(tab, 1, 512); q.fill(y, 0.0f, 16384).wait();
        ActK a{sycl::malloc_device<uint32_t>(2048, q), sycl::malloc_device<float>(256, q), sycl::malloc_device<uint32_t>(256, q)}; quantize_act<2048>(q, x, a).wait();
        printf("%s\n", title);
        auto t = [&](const char* name, int N, std::function<void()> f) {
            double best = 1e9, host = 0, gb = 1e9; for (int r = 0; r < 7; r++) { q.wait(); double s = now(); for (int i = 0; i < N; i++) f(); double m = now(); q.wait(); double e = now(); if (e - s < best) { best = e - s; host = m - s; } }
            ex::command_graph G{q.get_context(), q.get_device()}; G.begin_recording(q); for (int i = 0; i < N; i++) f(); G.end_recording(q); auto E = G.finalize();
            for (int r = 0; r < 7; r++) { q.wait(); double s = now(); q.ext_oneapi_graph(E); q.wait(); gb = std::min(gb, now() - s); }
            printf("  %-44s %5.1f us each (host submit %4.1f) | recorded %5.1f us\n", name, best / N, host / N, gb / N); };
        t("empty, 4096 threads", 400, [&] { q.parallel_for(sycl::nd_range<1>(65536, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { if (it.get_global_linear_id() == 0) y[0] = 1; }); });
        t("quantize_act 2048", 400, [&] { quantize_act<2048>(q, x, a); });
        t("BF16 2048 x 64", 400, [&] { float_mv<uint16_t, 2048, 16>(q, reinterpret_cast<uint16_t*>(w), 64, x, y); });
        t("F32 2048 x 256", 400, [&] { float_mv<float, 2048, 16>(q, reinterpret_cast<float*>(w), 256, x, y); });
        t("Q3_K 2048 x 32", 400, [&] { dense_mv<DFmt::Q3_K, 2048, 4>(q, w, 32, a, y, tab); });
        t("Q8_0 2048 x 512", 400, [&] { dense_mv<DFmt::Q8_0, 2048, 4>(q, w, 512, a, y, tab); });
        t("Q5_K 4096 x 2048 (same weights each time)", 400, [&] { dense_mv<DFmt::Q5_K, 2048, 1>(q, w, 4096, a, y, tab); });
        q.wait(); for (void* p : {(void*)x, (void*)y, (void*)w, (void*)tab, (void*)a.q, (void*)a.d, (void*)a.s, (void*)pool}) if (p) sycl::free(p, q);
    };
    auto handler = [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }; sycl::property::queue::in_order io;
    suite("plain in-order queue", sycl::queue(dev, io), 0);
    suite("+ error handler", sycl::queue(dev, handler, io), 0);
    suite("+ error handler + 2 GiB allocated", sycl::queue(dev, handler, io), size_t(2) << 30);
}
