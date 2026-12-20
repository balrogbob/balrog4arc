// Correctness and speed test for the fused MoE kernels. Random bytes are valid in every format.
// Usage: bench_moe [layers_in_pool=8] [IQ2_S experts from tools/extract_experts.py]   (IQ3_S needs about 0.33 GiB of VRAM per pool layer)
#include <cmath>
#include "kernels_moe.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
using namespace b4a;
static double now() { using c = std::chrono::steady_clock; return std::chrono::duration<double>(c::now().time_since_epoch()).count(); }

struct Fx {
    sycl::queue& q; std::mt19937_64 rng{42}; int fails = 0;
    template <class T> T* dev(size_t n) { T* p = sycl::malloc_device<T>(n, q); if (!p) { printf("VRAM allocation of %zu MiB refused\n", n * sizeof(T) >> 20); std::exit(2); } return p; }
    template <class T> T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); q.memcpy(p, v.data(), v.size() * sizeof(T)).wait(); return p; }
};

template <Fmt F> static void random_rows(std::mt19937_64& r, uint8_t* p, size_t rows, int K) {
    size_t n = rows * row_bytes<F>(K); for (size_t i = 0; i + 8 <= n; i += 8) { uint64_t v = r(); std::memcpy(p + i, &v, 8); }
    for (size_t b = 0; b < n / Tr<F>::block; b++) { uint16_t d = uint16_t(0x0C00 + (r() & 0x7FF)) | uint16_t((r() & 1) << 15); std::memcpy(p + b * Tr<F>::block, &d, 2); }
}
template <Fmt F> static void cpu_row(const uint8_t* row, int K, const int8_t* xq, const float* xd, double& y, double& mag) {
    int8_t w[256]; float s[16]; y = mag = 0;
    for (int b = 0; b < K / 256; b++) { decode_block<F>(row + b * Tr<F>::block, w, s);
        for (int r = 0; r < 16; r++) { long a = 0; for (int i = 0; i < 16; i++) a += long(w[16 * r + i]) * xq[256 * b + 16 * r + i];
            double t = double(s[r]) * xd[(256 * b + 16 * r) / 32] * a; y += t; mag += std::fabs(t); } }
}

template <Fmt G, Fmt D, bool BG, bool BD, int SPLIT> static void check(Fx& f, const uint32_t* tg, const uint32_t* td, const char* file = nullptr) {
    constexpr auto m = moe_blob<G, D>(); auto& q = f.q; const int NE = 16;  // 16 distinct experts are enough to catch indexing bugs
    std::vector<uint8_t> raw(m.bytes * NE), pk(m.bytes * NE);
    if (file) { FILE* fp = fopen(file, "rb"); size_t n = fp ? fread(raw.data(), 1, raw.size(), fp) : 0; if (fp) fclose(fp); if (n != raw.size()) { printf("[check] cannot read %s\n", file); f.fails++; return; } }
    for (int e = 0; e < NE; e++) { uint8_t *s = &raw[e * m.bytes], *d = &pk[e * m.bytes];
        if (!file) { random_rows<G>(f.rng, s, 1024, 2048); random_rows<D>(f.rng, s + m.dn_off, 2048, 512); }
        for (int r = 0; r < 1024; r++) repack_row<G>(s + size_t(r) * m.gu_rb, d + size_t(r) * m.gu_rb, 2048);
        for (int r = 0; r < 2048; r++) repack_row<D>(s + m.dn_off + size_t(r) * m.dn_rb, d + m.dn_off + size_t(r) * m.dn_rb, 512); }
    uint8_t* dv = f.up(pk); std::vector<const uint8_t*> ptr(256); for (int e = 0; e < 256; e++) ptr[e] = dv + (e % NE) * m.bytes;
    std::vector<int> ids{250, 3, 17, 92, 141, 8, 77, 200}; std::vector<float> wt{.3f, .2f, .15f, .1f, .1f, .07f, .05f, .03f};
    std::vector<int8_t> xq(2048); std::vector<float> xd(64); std::vector<uint32_t> xw(512); std::vector<float> xs(64);
    for (auto& v : xq) v = int8_t(int(f.rng() % 255) - 127); for (auto& v : xd) v = 0.001f + (f.rng() % 1000) * 1e-5f;
    for (int sb = 0; sb < 64; sb++) { int ln = sb / 4, i = sb % 4; xs[i * 16 + ln] = xd[sb]; for (int k = 0; k < 8; k++) std::memcpy(&xw[(i * 8 + k) * 16 + ln], &xq[sb * 32 + k * 4], 4); }
    auto* P = f.up(ptr); auto* ID = f.up(ids); auto* WT = f.up(wt); ActQ8 X{f.up(xw), f.up(xs)}, H{f.dev<uint32_t>(1024), f.dev<float>(128)}; float* Y = f.dev<float>(2048);
    moe_gate_up<G, BG>(q, P, ID, X, H, tg); moe_down<D, BD, SPLIT>(q, P, ID, WT, m.dn_off, H, Y, td); q.wait();
    std::vector<uint32_t> hq(1024); std::vector<float> hd(128), y(2048); q.memcpy(hq.data(), H.q, 4096); q.memcpy(hd.data(), H.d, 512); q.memcpy(y.data(), Y, 8192).wait();

    std::vector<int8_t> hx(8 * 512); int off1 = 0, bad = 0; double derr = 0, yerr = 0;
    for (int e = 0; e < 8; e++) for (int b = 0; b < 16; b++) { double v[32], mx = 0; const uint8_t* s = &raw[(ids[e] % NE) * m.bytes];
        for (int r = 0; r < 32; r++) { double g, u, mg; size_t o = size_t(b * 32 + r) * m.gu_rb; cpu_row<G>(s + o, 2048, xq.data(), xd.data(), g, mg); cpu_row<G>(s + m.up_off + o, 2048, xq.data(), xd.data(), u, mg);
            v[r] = g / (1 + std::exp(-g)) * u; mx = std::max(mx, std::fabs(v[r])); }
        derr = std::max(derr, std::fabs(hd[e * 16 + b] * 127.0 / mx - 1));
        for (int r = 0; r < 32; r++) { int8_t z; std::memcpy(&z, reinterpret_cast<char*>(&hq[e * 128 + (r >> 2) * 16 + b]) + (r & 3), 1); hx[e * 512 + b * 32 + r] = z;
            double t = v[r] * 127 / mx; if (z != int(std::rint(t))) { if (std::fabs(t - z) < 0.502) off1++; else bad++; } } }
    for (int r = 0; r < 2048; r++) { double sum = 0, mag = 0; for (int e = 0; e < 8; e++) { double a, g; cpu_row<D>(&raw[(ids[e] % NE) * m.bytes] + m.dn_off + size_t(r) * m.dn_rb, 512, &hx[e * 512], &hd[e * 16], a, g); sum += wt[e] * a; mag += wt[e] * g; }
        yerr = std::max(yerr, std::fabs(y[r] - sum) / mag); }
    bool ok = bad == 0 && derr < 1e-4 && yerr < 1e-5; f.fails += !ok;
    printf("[check] %s gate/up %-7s down %-7s baked %d/%d split %d: %s  (int8 wrong %d, rounding ties %d, scale err %.1e, output err %.1e)\n", file ? "REAL  " : "random", Tr<G>::name, Tr<D>::name, BG, BD, SPLIT, ok ? "PASS" : "FAIL", bad, off1, derr, yerr);
    for (void* p : {(void*)dv, (void*)P, (void*)ID, (void*)WT, (void*)X.q, (void*)X.d, (void*)H.q, (void*)H.d, (void*)Y}) sycl::free(p, q);
}

// 40 layers per "token", random experts each time, one wait at the end, as the engine will run.
template <Fmt G, Fmt D, bool BG, bool BD, int SPLIT> static void speed(Fx& f, const uint32_t* tg, const uint32_t* td, uint8_t* pool, size_t pool_bytes) {
    constexpr auto m = moe_blob<G, D>(); auto& q = f.q; const int L = 40, NT = 24; const size_t slots = pool_bytes / m.bytes;
    std::vector<const uint8_t*> ptr(size_t(256) * L); for (auto& p : ptr) p = pool + (f.rng() % slots) * m.bytes;
    std::vector<int> ids(8 * L * NT); for (auto& v : ids) v = f.rng() % 256;
    auto* P = f.up(ptr); auto* ID = f.up(ids); auto* WT = f.up(std::vector<float>(8, 0.125f)); ActQ8 X{f.up(std::vector<uint32_t>(512, 0x01FF0302u)), f.up(std::vector<float>(64, 0.01f))}, H{f.dev<uint32_t>(1024), f.dev<float>(128)}; float* Y = f.dev<float>(2048);
    auto run = [&](int t, int mode) { for (int l = 0; l < L; l++) { const int* id = ID + (t * L + l) * 8; auto** p = P + 256 * l;
        if (mode != 2) moe_gate_up<G, BG>(q, p, id, X, H, tg); if (mode != 1) moe_down<D, BD, SPLIT>(q, p, id, WT, m.dn_off, H, Y, td); } q.wait(); };
    double med[3]; for (int mode = 0; mode < 3; mode++) { run(0, mode); run(1, mode); std::vector<double> v; for (int t = 2; t < NT; t++) { double a = now(); run(t, mode); v.push_back(now() - a); } std::sort(v.begin(), v.end()); med[mode] = v[v.size() / 2]; }
    double gb = 8.0 * L * m.dn_off / 1e9, db = 8.0 * L * m.dn_rb * 2048 / 1e9;
    printf("[speed] gate/up %-7s down %-7s baked %d/%d split %d: %5.2f ms per 40 layers = %3.0f GB/s  (gate/up %5.2f ms %3.0f GB/s, down %5.2f ms %3.0f GB/s)\n", Tr<G>::name, Tr<D>::name, BG, BD, SPLIT,
        med[0] * 1e3, (gb + db) / med[0] / 1e9 * 1e9, med[1] * 1e3, gb / med[1], med[2] * 1e3, db / med[2]);
    for (void* p : {(void*)P, (void*)ID, (void*)WT, (void*)X.q, (void*)X.d, (void*)H.q, (void*)H.d, (void*)Y}) sycl::free(p, q);
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0); int layers = argc > 1 ? std::atoi(argv[1]) : 8;
    sycl::device dev; bool found = false; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) { dev = d; found = true; }
    if (!found) { printf("No Arc GPU found\n"); return 1; }
    sycl::queue q(dev, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    printf("%s\n", dev.get_info<sycl::info::device::name>().c_str()); Fx f{q};
    auto *xxs2 = f.up(grid_table<Fmt::IQ2_XXS>()), *xs2 = f.up(grid_table<Fmt::IQ2_XS>()), *s2 = f.up(grid_table<Fmt::IQ2_S>()), *xxs3 = f.up(grid_table<Fmt::IQ3_XXS>()), *s3 = f.up(grid_table<Fmt::IQ3_S>()), *bx3 = f.up(signed_table<Fmt::IQ3_XXS>()), *bs3 = f.up(signed_table<Fmt::IQ3_S>());
    using enum Fmt;
    check<IQ3_S, IQ3_S, false, false, 1>(f, s3, s3); check<IQ3_S, IQ3_S, true, true, 2>(f, bs3, bs3);
    check<IQ3_XXS, IQ3_XXS, false, false, 2>(f, xxs3, xxs3); check<IQ3_XXS, IQ3_XXS, true, true, 1>(f, bx3, bx3);
    check<IQ2_S, IQ2_S, false, false, 2>(f, s2, s2); check<IQ2_XS, IQ2_XS, false, false, 2>(f, xs2, xs2); check<IQ2_XXS, IQ2_XXS, false, false, 2>(f, xxs2, xxs2);
    if (argc > 2) check<IQ2_S, IQ2_S, false, false, 2>(f, s2, s2, argv[2]);
    {   // Registers that did not fit: neither number shows up as a compiler warning when arrays go to private memory.
        int n = 0, bad = 0; auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(q.get_context(), {dev});
        for (auto id : kb.get_kernel_ids()) { std::string nm = id.get_name(); if (nm.find("moe_") == std::string::npos) continue; n++;
            auto k = kb.get_kernel(id); size_t pm = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(dev); size_t sp = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(dev);
            if (pm || sp) { bad++; printf("[memory] %zu B private, %zu B spill: %.110s\n", pm, sp, nm.c_str()); } }
        printf("[memory] %d of %d MoE kernels use private or spill memory\n", bad, n); }
    if (f.fails) { printf("%d checks FAILED, skipping speed tests\n", f.fails); return 1; }
    size_t bytes = size_t(layers) * 256 * moe_blob<IQ3_S, IQ3_S>().bytes; uint8_t* pool = f.dev<uint8_t>(bytes);
    { auto* w = reinterpret_cast<uint64_t*>(pool); q.parallel_for(sycl::range<1>(bytes / 8), [=](sycl::id<1> i) { uint64_t v = (i[0] + 1) * 0x9E3779B97F4A7C15ull; v ^= v >> 31; v *= 0xBF58476D1CE4E5B9ull; w[i] = v ^ (v >> 29); }).wait(); }
    printf("pool: %.2f GiB of random weights\n", bytes / 1073741824.0);
    speed<IQ3_S, IQ3_S, false, false, 1>(f, s3, s3, pool, bytes); speed<IQ3_S, IQ3_S, true, true, 1>(f, bs3, bs3, pool, bytes);
    speed<IQ3_S, IQ3_S, false, false, 2>(f, s3, s3, pool, bytes); speed<IQ3_S, IQ3_S, true, true, 2>(f, bs3, bs3, pool, bytes);
    speed<IQ3_XXS, IQ3_XXS, false, false, 2>(f, xxs3, xxs3, pool, bytes); speed<IQ2_S, IQ2_S, false, false, 2>(f, s2, s2, pool, bytes);
    speed<IQ2_XS, IQ2_XS, false, false, 2>(f, xs2, xs2, pool, bytes); speed<IQ2_XXS, IQ2_XXS, false, false, 2>(f, xxs2, xxs2, pool, bytes);
    sycl::free(pool, q); return 0;
}
