// Which ternary kernel shapes are right? Random codes and activations, compared with the CPU, for each read-ahead L and token count T.
#include "kernels_ternary.hpp"
#include <random>
#include <cstdio>
using namespace b4a;
int main() {
    sycl::device dev; for (auto& p : sycl::platform::get_platforms()) if (p.get_backend() == sycl::backend::ext_oneapi_level_zero) for (auto& d : p.get_devices()) if (d.has(sycl::aspect::ext_intel_matrix)) dev = d;
    sycl::queue q(dev, sycl::property::queue::in_order{}); constexpr int K = 5120, N = 64, B = K / 128; std::mt19937 r(3); std::vector<uint8_t> w(tern_bytes(N, K)); std::vector<int8_t> x(8 * K); std::vector<float> d(8 * B); std::vector<int> s(8 * B);
    for (auto& v : x) v = int8_t(r() % 255 - 127); for (auto& v : d) v = 0.5f + r() % 100 * 0.01f; for (int i = 0; i < 8 * B; i++) { s[i] = 0; for (int k = 0; k < 128; k++) s[i] += x[i * 128 + k]; }
    std::vector<int> c(N * K); std::vector<float> sc(N * B);
    for (int n = 0; n < N; n++) { uint8_t* g = &w[n / 16 * tern_group(K)]; for (int b = 0; b < B; b++) { sc[n * B + b] = 0.25f * (1 + r() % 8); const half h = sc[n * B + b]; std::memcpy(g + B * 512 + (b * 16 + n % 16) * 2, &h, 2);
        for (int k = 0; k < 128; k++) { const int v = r() % 3; c[n * K + b * 128 + k] = v - 1; reinterpret_cast<uint32_t*>(g)[b * 128 + n % 16 / 8 * 64 + k / 16 * 8 + n % 8] |= uint32_t(v) << (2 * (k % 16)); } } }
    auto dev_of = [&]<class V>(const std::vector<V>& v) { V* p = sycl::malloc_device<V>(v.size(), q); q.memcpy(p, v.data(), v.size() * sizeof(V)).wait(); return p; };
    auto *wd = dev_of(w); ActT a{dev_of(x), dev_of(d), dev_of(s)}; float* yd = sycl::malloc_device<float>(8 * N, q);
    auto one = [&]<int L, int T> { q.fill(yd, 777.0f, 8 * N); tern_mv<K, 4, T, L>(q, wd, N, a, yd); std::vector<float> y(8 * N); q.memcpy(y.data(), yd, 32 * N).wait_and_throw(); int bad = 0; double e0 = 0;
        for (int t = 0; t < T; t++) for (int n = 0; n < N; n++) { double e = 0; for (int b = 0; b < B; b++) { int z = 0; for (int k = 0; k < 128; k++) z += c[n * K + b * 128 + k] * x[t * K + b * 128 + k]; e += double(z) * d[t * B + b] * sc[n * B + b]; } if (!t && !n) e0 = e; bad += std::fabs(y[t * N + n] - e) > 1 + 1e-4 * std::fabs(e); }
        printf("L %d T %d: %s, %d of %d wrong (first: got %.1f, want %.1f)\n", L, T, bad ? "WRONG" : "right", bad, N * T, y[0], e0); };
    one.template operator()<1, 1>(); one.template operator()<2, 1>(); one.template operator()<4, 1>(); one.template operator()<1, 2>(); one.template operator()<2, 2>(); one.template operator()<1, 4>(); one.template operator()<2, 4>(); one.template operator()<1, 8>(); return 0;
}
