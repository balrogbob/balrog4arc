// Is a graphics unit without XMX, such as the Iris Xe inside a processor, faster at MOSS-Image than the processor itself? Its two heaviest operations, checked
// against plain calculations and measured: the int8 matrix product (dp4a) and the product of floats that attention consists of, in fp16 and in fp32.
// Runs only on a device that has no XMX.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>
namespace es = sycl::ext::intel::esimd; using half = sycl::half;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// out[t][n] = scale[n] xs[t] w x. w: [n/8][k/4][8 rows][4 columns], as on the card. x: [t/T][k/16][T tokens][16 bytes]. G groups of 8 rows to a thread.
template <int T, int G> void product(sycl::queue& q, const int8_t* w, const float* scale, const int8_t* x, const float* xs, int N, int K, int S, float* out) {
    q.parallel_for(sycl::nd_range<2>({size_t(N / (8 * G)), size_t(S / T)}, {1, 1}), [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        const size_t g = it.get_group(0) * G, b = it.get_group(1); es::simd<int32_t, 8 * T * G> acc = 0; const int8_t *wp = w + g * 8 * K, *xp = x + b * T * K;
        for (int k = 0; k < K; k += 16, wp += 128, xp += 16 * T) {
            es::simd<int32_t, 4 * T> v = es::block_load<int32_t, 4 * T>(reinterpret_cast<const int32_t*>(xp)); es::simd<int32_t, 32 * G> m;
#pragma unroll
            for (int i = 0; i < G; i++) m.template select<32, 1>(i * 32) = es::block_load<int32_t, 32>(reinterpret_cast<const int32_t*>(wp + size_t(i) * 8 * K));
#pragma unroll
            for (int c = 0; c < 4; c++) {
#pragma unroll
                for (int i = 0; i < G; i++) { es::simd<int32_t, 8> a = m.template select<8, 1>(i * 32 + c * 8);
#pragma unroll
                    for (int t = 0; t < T; t++) { es::simd<int32_t, 8> s = acc.template select<8, 1>((i * T + t) * 8), o = v.template replicate_w<8, 1>(t * 4 + c); acc.template select<8, 1>((i * T + t) * 8) = es::dp4a<int32_t, int32_t, int32_t, int32_t, 8>(s, a, o); } } } }
#pragma unroll
        for (int i = 0; i < G; i++) { es::simd<float, 8> s = es::block_load<float, 8>(scale + (g + i) * 8);
#pragma unroll
            for (int t = 0; t < T; t++) { es::simd<float, 8> r = acc.template select<8, 1>((i * T + t) * 8); r *= s * xs[b * T + t]; es::block_store(out + (b * T + t) * N + (g + i) * 8, r); } }
    });
}
// out[h][t][n] = a b for `heads` separate products. b: [h][n/L][k][L], a: [h][t/T][k][T]. L: the lanes of a register.
template <class F, int T, int G> void floats(sycl::queue& q, const F* a, const F* b, int heads, int N, int K, int S, F* out) {
    constexpr int L = 32 / sizeof(F); q.parallel_for(sycl::nd_range<3>({size_t(heads), size_t(N / (L * G)), size_t(S / T)}, {1, 1, 1}), [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
        const size_t h = it.get_group(0), g = it.get_group(1) * G, j = it.get_group(2); es::simd<F, L * T * G> acc = F(0); const F *bp = b + (h * N + g * L) * K, *ap = a + (h * S + j * T) * K;
        for (int k = 0; k < K; k += 4, bp += 4 * L, ap += 4 * T) { es::simd<F, 4 * T> v = es::block_load<F, 4 * T>(ap); es::simd<F, 4 * L * G> m;
#pragma unroll
            for (int i = 0; i < G; i++) m.template select<4 * L, 1>(i * 4 * L) = es::block_load<F, 4 * L>(bp + size_t(i) * L * K);
#pragma unroll
            for (int c = 0; c < 4; c++) {
#pragma unroll
                for (int i = 0; i < G; i++) { es::simd<F, L> y = m.template select<L, 1>((i * 4 + c) * L);
#pragma unroll
                    for (int t = 0; t < T; t++) { es::simd<F, L> o = v.template replicate_w<L, 1>(c * T + t); acc.template select<L, 1>((i * T + t) * L) += y * o; } } } }
#pragma unroll
        for (int i = 0; i < G; i++) {
#pragma unroll
            for (int t = 0; t < T; t++) { es::simd<F, L> r = acc.template select<L, 1>((i * T + t) * L); es::block_store(out + (h * S + j * T + t) * N + (g + i) * L, r); } }
    });
}
int main() try {
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(90)); fputs("stopped: longer than 90 s\n", stderr); std::_Exit(3); }).detach();
    sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (!found && d.is_gpu() && !d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
    if (!found) { puts("no graphics unit without XMX found"); return 1; }
    sycl::queue q(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{}); printf("%s, %u units, %.1f GiB\n", dev.get_info<sycl::info::device::name>().c_str(), dev.get_info<sycl::info::device::max_compute_units>(), double(dev.get_info<sycl::info::device::global_mem_size>()) / (1 << 30)); fflush(stdout);
    std::mt19937 rng(1); bool good = true;
    // Small first, then the size of the real thing. The time is that of the second half of the runs.
    auto measure = [&](const char* what, double work, auto&& go) { go(); q.wait_and_throw(); double t0 = now(); go(); q.wait_and_throw(); const double one = now() - t0; const int n = std::max(1, int(4.0 / std::max(one, 1e-4))); t0 = now(); for (int i = 0; i < n; i++) { go(); if (i % 4 == 3) q.wait(); } q.wait_and_throw(); const double t = (now() - t0) / n; printf("%-30s %7.1f ms, %.2f T multiplications/s\n", what, t * 1e3, work / t * 1e-12); fflush(stdout); };
    auto ints = [&]<int T, int G>(std::integral_constant<int, T>, std::integral_constant<int, G>, int N, int K, int S, bool time) {
        int8_t *w = sycl::malloc_device<int8_t>(size_t(N) * K, q), *x = sycl::malloc_device<int8_t>(size_t(S) * K, q); float *sc = sycl::malloc_device<float>(N, q), *xs = sycl::malloc_device<float>(S, q), *o = sycl::malloc_device<float>(size_t(N) * S, q);
        std::vector<int8_t> hw(size_t(N) * K), hx(size_t(S) * K); for (auto* v : {&hw, &hx}) for (auto& a : *v) a = int8_t(int(rng() % 255) - 127); std::vector<float> hs(N), hxs(S), y(size_t(N) * S); for (auto& a : hs) a = 1e-3f * float(rng() % 1000 + 1); for (auto& a : hxs) a = 1e-3f * float(rng() % 1000 + 1);
        q.memcpy(w, hw.data(), hw.size()); q.memcpy(x, hx.data(), hx.size()); q.memcpy(sc, hs.data(), hs.size() * 4); q.memcpy(xs, hxs.data(), hxs.size() * 4); product<T, G>(q, w, sc, x, xs, N, K, S, o); q.memcpy(y.data(), o, y.size() * 4).wait_and_throw();
        double worst = 0; for (int i = 0; i < 300; i++) { const size_t n = rng() % N, t = rng() % S; int64_t s = 0; for (int k = 0; k < K; k++) s += int(hw[n / 8 * 8 * K + k / 4 * 32 + n % 8 * 4 + k % 4]) * int(hx[t / T * T * K + k / 16 * 16 * T + t % T * 16 + k % 16]); const double e = double(s) * hs[n] * hxs[t]; worst = std::max(worst, std::fabs(e - y[t * N + n]) / (std::fabs(e) + 1e-3)); }
        good &= worst < 1e-5; printf("int8 %d x %d at once, %d x %d x %d: worst error %.1e %s\n", T, G * 8, N, K, S, worst, worst < 1e-5 ? "ok" : "WRONG"); fflush(stdout); if (time) measure("  int8 product", double(N) * K * S, [&] { product<T, G>(q, w, sc, x, xs, N, K, S, o); }); for (void* p : {(void*)w, (void*)x, (void*)sc, (void*)xs, (void*)o}) sycl::free(p, q); };
    auto reals = [&]<class F, int T, int G>(F, std::integral_constant<int, T>, std::integral_constant<int, G>, int H, int N, int K, int S, bool time) { constexpr int L = 32 / sizeof(F);
        F *a = sycl::malloc_device<F>(size_t(H) * S * K, q), *b = sycl::malloc_device<F>(size_t(H) * N * K, q), *o = sycl::malloc_device<F>(size_t(H) * S * N, q); std::normal_distribution<float> nd; std::vector<F> ha(size_t(H) * S * K), hb(size_t(H) * N * K), y(size_t(H) * S * N); for (auto* v : {&ha, &hb}) for (auto& e : *v) e = F(nd(rng));
        q.memcpy(a, ha.data(), ha.size() * sizeof(F)); q.memcpy(b, hb.data(), hb.size() * sizeof(F)); floats<F, T, G>(q, a, b, H, N, K, S, o); q.memcpy(y.data(), o, y.size() * sizeof(F)).wait_and_throw(); double worst = 0;
        for (int i = 0; i < 300; i++) { const size_t h = rng() % H, n = rng() % N, t = rng() % S; double s = 0, z = 0; for (int k = 0; k < K; k++) { const double u = double(float(ha[(h * S + t / T * T) * K + k * T + t % T])) * float(hb[(h * N + n / L * L) * K + k * L + n % L]); s += u; z += std::fabs(u); } worst = std::max(worst, std::fabs(s - float(y[(h * S + t) * N + n])) / z); }
        const double most = sizeof(F) == 2 ? 5e-3 : 1e-5; good &= worst < most; printf("%s %d x %d at once, %d heads, %d x %d x %d: worst error %.1e %s\n", sizeof(F) == 2 ? "fp16" : "fp32", T, G * L, H, N, K, S, worst, worst < most ? "ok" : "WRONG"); fflush(stdout); if (time) measure("  product of floats", double(H) * N * K * S, [&] { floats<F, T, G>(q, a, b, H, N, K, S, o); }); for (F* p : {a, b, o}) sycl::free(p, q); };
    auto c = []<int V>() { return std::integral_constant<int, V>{}; };
#define C(v) c.template operator()<v>()
    ints(C(16), C(4), 256, 256, 32, false); ints(C(16), C(4), 3072, 3072, 1056, true); ints(C(16), C(4), 3072, 3072, 4128, true); ints(C(24), C(3), 3072, 3072, 4128, true); ints(C(12), C(6), 3072, 3072, 4128, true);
    reals(half(0), C(16), C(4), 1, 256, 128, 32, false); reals(half(0), C(16), C(4), 4, 4096, 128, 4128, true); reals(half(0), C(24), C(2), 4, 4096, 128, 4128, true); reals(float(0), C(16), C(4), 4, 4096, 128, 4128, true);
    puts(good ? "everything is right" : "SOMETHING IS WRONG"); return good ? 0 : 2;
} catch (const std::exception& e) { printf("error: %s\n", e.what()); return 1; }
