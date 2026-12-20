// Finds the bit order of XMX products with 2-bit unsigned weights and int8 activations. One small kernel, one thread.
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <random>
#include <cstdio>
namespace es = sycl::ext::intel::esimd;
int main() {
    sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    sycl::queue q(dev, sycl::property::queue::in_order{}); constexpr int T = 512; std::mt19937 r(1);
    auto* w = sycl::malloc_shared<uint32_t>(T * 16, q); auto* x = sycl::malloc_shared<int8_t>(T * 32, q); auto* y = sycl::malloc_shared<int>(T * 8, q);
    for (int i = 0; i < T * 16; i++) w[i] = r(); for (int i = 0; i < T * 32; i++) x[i] = int8_t(r() % 255 - 127);
    q.parallel_for(sycl::nd_range<1>(1, 1), [=](sycl::nd_item<1>) [[intel::sycl_explicit_simd]] {
        for (int t = 0; t < T; t++) { es::simd<uint32_t, 16> a = es::block_load<uint32_t, 16>(w + t * 16); es::simd<int8_t, 32> b = es::block_load<int8_t, 32>(x + t * 32);
            es::simd<int, 8> z = es::xmx::dpas<8, 1, int, int, uint32_t, int8_t, es::xmx::dpas_argument_type::u2, es::xmx::dpas_argument_type::s8>(es::simd<int, 8>(0), a, b); es::block_store<int, 8>(y + t * 8, z); } }).wait();
    // Candidate orders: weight for lane l, step s (4 activations), element e.
    auto code = [&](int t, int bit) { return int(w[t * 16 + bit / 32] >> (bit % 32) & 3); }; int found = 0;
    auto test = [&](const char* name, auto at) { int bad = 0; for (int t = 0; t < T; t++) for (int l = 0; l < 8; l++) { int z = 0; for (int s = 0; s < 8; s++) for (int e = 0; e < 4; e++) z += code(t, at(l, s, e)) * x[t * 32 + s * 4 + e]; bad += z != y[t * 8 + l]; } printf("%-44s %s (%d of %d differ)\n", name, bad ? "no" : "YES", bad, T * 8); found += !bad; };
    test("byte s*8 + l, element at 2e", [](int l, int s, int e) { return (s * 8 + l) * 8 + 2 * e; });
    test("dword (s/4)*8 + l, byte s%4, element at 2e", [](int l, int s, int e) { return ((s / 4) * 8 + l) * 32 + (s % 4) * 8 + 2 * e; });
    test("dword (s/4)*8 + l, element e in byte e", [](int l, int s, int e) { return ((s / 4) * 8 + l) * 32 + e * 8 + (s % 4) * 2; });
    test("byte l*8 + s", [](int l, int s, int e) { return (l * 8 + s) * 8 + 2 * e; });
    test("dword s%8 low byte only", [](int l, int s, int e) { return ((s * 8 + l) % 16) * 32 + 2 * e; });
    printf("%s\n", found ? "layout found" : "layout unknown"); return 0;
}
