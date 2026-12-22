// Checks the CPU kernels (cpu_kernels.hpp) against plain arithmetic, in every format, and times them. Needs no GPU.
#include "mixed_format.hpp"
#include "cpu_kernels.hpp"
#include <chrono>
#include <cstdio>
#include <random>
#include <thread>
#include <vector>
using namespace b4a;
static double secs() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main() { setvbuf(stdout, nullptr, _IONBF, 0);
    const cpu::Isa best = cpu::isa(); printf("this CPU: %s\n", best == cpu::Isa::Vnni ? "AVX2 with VNNI" : best == cpu::Isa::Avx2 ? "AVX2" : "neither: nothing to test"); if (best == cpu::Isa::None) return 0;
    std::mt19937 rng(5); std::normal_distribution<float> nd; int bad = 0; const int T = 4;
    for (uint32_t type : {18u, 21u, 22u, 23u, 20u, 42u, 2u, 8u, 12u, 13u, 14u}) { const bool down = type == 20 || type == 42; const int K = down ? 640 : 2560, N = down ? 2560 : 640, span = cpu::scale_span(type); const size_t rb = cpu::row_size(type, K);
        std::vector<uint8_t> src(rb * N), w(cpu::packed_row(type, K) * N + 64); for (auto& c : src) c = uint8_t(rng()); const size_t blk = type == 42 ? 18 : rb / (K / span); auto put = [&](size_t i) { const sycl::half h(0.001f * (1 + (rng() % 256) / 255.f)); std::memcpy(&src[i], &h, 2); }; for (size_t i = 0; i < src.size(); i += blk) { if (type == 14) put(i + 208); else if (type == 12 || type == 13) { put(i); put(i + 2); } else put(i); }
        if (!cpu::pack(type, src.data(), w.data(), N, K)) { printf("type %u: cannot pack\n", type); bad++; continue; }
        std::vector<float> x(size_t(T) * K), d(T * K / 32), s(d.size()); std::vector<int8_t> q(x.size()); for (auto& v : x) v = nd(rng); cpu::Act a[T]; for (int t = 0; t < T; t++) { cpu::to_int8(&x[t * K], K, span, &q[t * K], &d[t * K / 32], &s[t * K / 32]); a[t] = {&q[t * K], &d[t * K / 32], &s[t * K / 32]}; }
        std::vector<double> want(size_t(T) * N); std::vector<float> row(K); double top = 0; for (int r = 0; r < N; r++) { any_row(type, &src[r * rb], K, row.data()); for (int t = 0; t < T; t++) { double z = 0; for (int c = 0; c < K; c++) z += double(row[c]) * q[t * K + c] * d[t * K / 32 + c / 32]; want[size_t(t) * N + r] = z; top = std::max(top, std::fabs(z)); } }
        printf("type %2u, %d x %d, %.2f MB\n", type, N, K, src.size() / 1e6);
        for (cpu::Isa on : {cpu::Isa::Avx2, cpu::Isa::Vnni}) { if (on == cpu::Isa::Vnni && best != cpu::Isa::Vnni) continue; for (int n : {1, T}) { std::vector<float> y(size_t(T) * N); float* yp[T]; for (int t = 0; t < T; t++) yp[t] = &y[size_t(t) * N];
            cpu::mul(type, w.data(), K, 0, N, a, n, yp, on); double e = 0; for (size_t i = 0; i < size_t(n) * N; i++) e = std::max(e, std::fabs(y[i] - want[i])); bad += !(e / top < 1e-5); int reps = 0; const double t0 = secs(); while (secs() - t0 < 0.4) { cpu::mul(type, w.data(), K, 0, N, a, n, yp, on); reps++; } const double us = (secs() - t0) / reps * 1e6;
            printf("  %s, %d input%s %s (error %.1e)  %7.0f us, %5.1f GB/s of weights, one core\n", on == cpu::Isa::Vnni ? "VNNI" : "AVX2", n, n > 1 ? "s:" : ": ", e / top < 1e-5 ? "ok" : "WRONG", e / top, us, src.size() * 1e-3 / us); } } }
    { std::vector<float> g(640), u(640), o(640); for (auto& v : g) v = nd(rng) * 6; for (auto& v : u) v = nd(rng); g[0] = 120; g[1] = -120; cpu::silu_mul(g.data(), u.data(), o.data(), 640); double e = 0; for (int i = 0; i < 640; i++) e = std::max(e, std::fabs(o[i] - g[i] / (1 + std::exp(-double(g[i]))) * u[i])); printf("SiLU: %s (error %.1e)\n", e < 1e-3 ? "ok" : "WRONG", e); bad += e >= 1e-3; }
    printf(bad ? "%d WRONG\n" : "all ok\n", bad); return bad;
}
