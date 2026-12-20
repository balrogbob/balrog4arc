// balrog4arc hardware probe: measures the numbers the engine design depends on.
// Largest device allocation is 5 GiB and everything is freed between tests.
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <vector>
namespace sx = sycl::ext::oneapi;
namespace mx = sycl::ext::oneapi::experimental::matrix;
using sycl::half; using bf16 = sx::bfloat16;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }
template <class F> static double best(int n, F f) { f(); double b = 1e9; for (int i = 0; i < n; i++) { double t = now(); f(); b = std::min(b, now() - t); } return b; }
static constexpr size_t MiB = 1ull << 20, GiB = 1ull << 30;

static void info(sycl::queue& q) {
    auto d = q.get_device();
    printf("[device] %s driver %s\n", d.get_info<sycl::info::device::name>().c_str(), d.get_info<sycl::info::device::driver_version>().c_str());
    printf("[device] EUs %u, clock %u MHz, VRAM %.2f GiB, max single alloc %.2f GiB, SLM %zu KiB\n",
        d.get_info<sycl::info::device::max_compute_units>(), d.get_info<sycl::info::device::max_clock_frequency>(),
        d.get_info<sycl::info::device::global_mem_size>() / double(GiB), d.get_info<sycl::info::device::max_mem_alloc_size>() / double(GiB),
        (size_t)d.get_info<sycl::info::device::local_mem_size>() / 1024);
    if (d.has(sycl::aspect::ext_intel_free_memory)) printf("[device] free VRAM %.2f GiB\n", d.get_info<sycl::ext::intel::info::device::free_memory>() / double(GiB));
    else printf("[device] free VRAM query unavailable\n");
    printf("[device] sub-groups:"); for (auto s : d.get_info<sycl::info::device::sub_group_sizes>()) printf(" %zu", s);
    printf(" | fp16 %d, matrix %d\n", d.has(sycl::aspect::fp16), d.has(sycl::aspect::ext_intel_matrix));
    try { for (auto& c : d.get_info<sx::experimental::info::device::matrix_combinations>())
        printf("[xmx] max M/N/K %zu/%zu/%zu exact M/N/K %zu/%zu/%zu types a%d b%d c%d\n", c.max_msize, c.max_nsize, c.max_ksize, c.msize, c.nsize, c.ksize, (int)c.atype, (int)c.btype, (int)c.ctype);
    } catch (std::exception& e) { printf("[xmx] query failed: %s\n", e.what()); }
}

static void read_bw(sycl::queue& q) {
    size_t bytes = 2 * GiB, n = bytes / 4;
    auto* p = sycl::malloc_device<uint32_t>(n, q); auto* out = sycl::malloc_device<uint32_t>(65536, q);
    if (!p || !out) { printf("[vram-read] alloc failed\n"); return; }
    q.fill(p, 1u, n).wait();
    size_t items = 65536, per = n / items / 8;  // each item streams uint8 vectors
    double t = best(5, [&] { q.parallel_for(sycl::nd_range<1>(items, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); size_t sgid = it.get_global_linear_id() / 16;
        const uint32_t* base = p + sgid * per * 8 * 16; sycl::vec<uint32_t, 8> a(0);
        for (size_t i = 0; i < per; i++) a += sg.load<8>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(base + i * 128));
        uint32_t s = 0; for (int k = 0; k < 8; k++) s += a[k]; out[it.get_global_linear_id()] = s; }).wait(); });
    uint64_t sum = 0; std::vector<uint32_t> h(65536); q.memcpy(h.data(), out, 65536 * 4).wait(); for (auto v : h) sum += v;
    printf("[vram-read] %.0f GB/s (check %s)\n", bytes / t / 1e9, sum == n ? "ok" : "BAD");
    sycl::free(p, q); sycl::free(out, q);
}

template <class A, class C, int K, int NC> static void xmx(sycl::queue& q, const char* name) {
    constexpr int M = 8, N = 8, L = 20000; size_t g = 32768;
    auto* out = sycl::malloc_device<C>(g / 8 * 64, q);
    try {
        double t = best(4, [&] { q.parallel_for(sycl::nd_range<1>(g, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(8)]] {
            auto sg = it.get_sub_group();
            mx::joint_matrix<sycl::sub_group, A, mx::use::a, M, K, mx::layout::row_major> a;
            mx::joint_matrix<sycl::sub_group, A, mx::use::b, K, N, mx::layout::ext_intel_packed> b;
            mx::joint_matrix<sycl::sub_group, C, mx::use::accumulator, M, N> c[NC];
            mx::joint_matrix_fill(sg, a, A(1)); mx::joint_matrix_fill(sg, b, A(1));
            for (int i = 0; i < NC; i++) mx::joint_matrix_fill(sg, c[i], C(0));
            for (int l = 0; l < L; l++) for (int i = 0; i < NC; i++) mx::joint_matrix_mad(sg, c[i], a, b, c[i]);
            C* o = out + (it.get_global_linear_id() / 8) * 64; auto gp = sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(o);
            for (int i = 0; i < NC; i++) mx::joint_matrix_store(sg, c[i], gp, N, mx::layout::row_major);
        }).wait(); });
        C v; q.memcpy(&v, out, sizeof(C)).wait();
        double macs = double(g / 8) * L * NC * M * N * K;
        printf("[xmx] %-5s %d acc: %.1f TMAC/s = %.1f TOPS (check %s)\n", name, NC, macs / t / 1e12, 2 * macs / t / 1e12, double(v) == double(L) * K ? "ok" : "BAD");
    } catch (std::exception& e) { printf("[xmx] %s failed: %s\n", name, e.what()); }
    sycl::free(out, q);
}

// Decode-shaped test: y = W4 * x with int8 activations and one fp16 scale per 32 weights.
static void matvec4(sycl::queue& q) {
    const size_t K = 2048, blocks = K / 32, rows = 1u << 20;
    auto* w = sycl::malloc_device<uint32_t>(rows * blocks * 4, q); auto* sc = sycl::malloc_device<half>(rows * blocks, q);
    auto* x = sycl::malloc_device<uint32_t>(blocks * 8, q); auto* y = sycl::malloc_device<float>(rows, q);
    if (!w || !sc || !x || !y) { printf("[q4-matvec] alloc failed\n"); return; }
    // Random weights, so lossless VRAM compression cannot flatter the result.
    auto rnd = [](uint64_t i) { i = (i + 1) * 0x9E3779B97F4A7C15ull; i ^= i >> 31; i *= 0xBF58476D1CE4E5B9ull; return uint32_t(i >> 32); };
    q.parallel_for(sycl::range<1>(rows * blocks * 4), [=](sycl::id<1> i) { w[i] = rnd(i[0]); }); q.fill(sc, half(0.5f), rows * blocks); q.fill(x, 0x02020202u, blocks * 8); q.wait();
    double bytes = double(rows * blocks) * 18;
    double t = best(5, [&] { q.parallel_for(sycl::nd_range<1>(rows * 16, 128), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); size_t r = it.get_global_linear_id() / 16; int ln = sg.get_local_linear_id(); float acc = 0;
        const uint32_t* wr = w + r * blocks * 4;
        for (int i = 0; i < int(blocks / 16); i++) {
            auto v = sg.load<4>(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(wr + i * 64));
            half s = sg.load(sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(sc + r * blocks + i * 16));
            const uint32_t* xb = x + (i * 16 + ln) * 8; int32_t d = 0;
            for (int k = 0; k < 4; k++) { uint32_t u = v[k];
                d = sx::dot_acc(u & 0x0F0F0F0Fu, int32_t(xb[k]), d); d = sx::dot_acc((u >> 4) & 0x0F0F0F0Fu, int32_t(xb[k + 4]), d); }
            acc += float(s) * float(d);
        }
        float s = sycl::reduce_over_group(sg, acc, sycl::plus<float>()); if (ln == 0) y[r] = s; }).wait(); });
    bool ok = true; for (size_t r : {size_t(0), rows / 2 + 7, rows - 1}) { float v; q.memcpy(&v, y + r, 4).wait(); double e = 0;
        for (size_t i = 0; i < blocks * 4; i++) { uint32_t u = rnd(r * blocks * 4 + i); for (int k = 0; k < 8; k++) e += (u >> (4 * k)) & 15; } ok &= double(v) == e; }
    printf("[q4-matvec] %.0f GB/s of quantized weights consumed, random data (check %s)\n", bytes / t / 1e9, ok ? "ok" : "BAD");
    sycl::free(w, q); sycl::free(sc, q); sycl::free(x, q); sycl::free(y, q);
}

static void latency(sycl::queue& q) {
    auto* p = sycl::malloc_device<float>(4096, q); q.fill(p, 0.f, 4096).wait();
    auto small = [&] { return q.parallel_for(sycl::nd_range<1>(4096, 64), [=](sycl::nd_item<1> it) { p[it.get_global_linear_id()] += 1.f; }); };
    double one = best(200, [&] { small().wait(); });
    int n = 400; double many = best(20, [&] { for (int i = 0; i < n; i++) small(); q.wait(); });
    double fused = best(20, [&] { q.parallel_for(sycl::nd_range<1>(4096, 64), [=](sycl::nd_item<1> it) {
        size_t i = it.get_global_linear_id(); for (int k = 0; k < 400; k++) { p[i] += 1.f; sycl::group_barrier(it.get_group()); } }).wait(); });
    printf("[dispatch] submit+wait %.1f us | %d chained tiny kernels %.2f ms (%.2f us each) | same work fused in 1 kernel %.2f ms\n", one * 1e6, n, many * 1e3, many / n * 1e6, fused * 1e3);
    sycl::free(p, q);
}

static void host(sycl::queue& q) {
    size_t bytes = 1 * GiB; auto* h = sycl::malloc_host<uint8_t>(bytes, q); auto* d = sycl::malloc_device<uint8_t>(bytes, q); auto* o = sycl::malloc_device<uint32_t>(4096, q);
    if (!h || !d || !o) { printf("[pcie] alloc failed\n"); return; }
    for (size_t i = 0; i < bytes; i += 4096) h[i] = 1;
    double up = best(4, [&] { q.memcpy(d, h, bytes).wait(); });
    double small = best(50, [&] { q.memcpy(d, h, 1 * MiB).wait(); });
    printf("[pcie] host->VRAM %.1f GB/s bulk, 1 MiB copy %.0f us\n", bytes / up / 1e9, small * 1e6);
    uint32_t seed = 1; auto rows = [&](int n) { return best(50, [&] { seed++; uint32_t s = seed; q.parallel_for(sycl::nd_range<1>(n * 16, 16), [=](sycl::nd_item<1> it) {
        uint64_t r = it.get_group_linear_id(); r = (r + 1) * 0x9E3779B97F4A7C15ull * s; r ^= r >> 29; size_t off = (r % (bytes / 80 - 1)) * 80;
        const uint32_t* a = (const uint32_t*)(h + off); int l = it.get_local_linear_id(); o[it.get_global_linear_id() & 4095] = a[l] + a[l + 2]; }).wait(); }); };
    double a = rows(16), b = rows(128);
    printf("[ple] random 72-byte rows read by GPU from system RAM: 1 token (16 rows) %.0f us, 8 tokens %.0f us\n", a * 1e6, b * 1e6);
    sycl::free(h, q); sycl::free(d, q); sycl::free(o, q);
}

static void bigalloc(sycl::queue& q) {
    for (double g : {3.5, 5.0}) { size_t n = size_t(g * GiB); uint8_t* p = nullptr; const char* r = "ok";
        try { p = sycl::malloc_device<uint8_t>(n, q); if (!p) r = "returned null"; else { q.memset(p + n - MiB, 7, MiB).wait(); uint8_t v = 0; q.memcpy(&v, p + n - 1, 1).wait(); if (v != 7) r = "BAD DATA"; } }
        catch (std::exception& e) { r = e.what(); }
        printf("[alloc] single %.1f GiB: %s\n", g, r); if (p) sycl::free(p, q); }
}

int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    for (auto& p : sycl::platform::get_platforms()) { if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) {
            sycl::queue q(d, sycl::property::queue::in_order{});
            auto run = [&](const char* n, auto f) { try { f(); } catch (std::exception& e) { printf("[%s] FAILED: %s\n", n, e.what()); } };
            run("info", [&] { info(q); }); run("vram-read", [&] { read_bw(q); }); run("q4-matvec", [&] { matvec4(q); });
            run("xmx", [&] { xmx<int8_t, int32_t, 32, 1>(q, "int8"); xmx<int8_t, int32_t, 32, 2>(q, "int8"); xmx<int8_t, int32_t, 32, 4>(q, "int8"); xmx<bf16, float, 16, 1>(q, "bf16"); xmx<bf16, float, 16, 4>(q, "bf16"); xmx<half, float, 16, 1>(q, "fp16"); });
            run("dispatch", [&] { latency(q); }); run("pcie", [&] { host(q); }); run("alloc", [&] { bigalloc(q); }); return 0; } }
    printf("No Level Zero GPU with XMX found\n"); return 1;
}
