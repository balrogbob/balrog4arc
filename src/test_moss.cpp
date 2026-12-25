// Runs MOSS-Image's transformer on inputs from a file and compares the result with a reference made by tests/moss_reference.py.
// Usage: test_moss model.safetensors case.safetensors [times]     The case holds: latent [128][h][w], context [n][4096], time [1], want [128][h][w].
#include <chrono>
#include <cstdio>
#include "engine_moss.hpp"
using namespace b4a; using namespace b4a::moss;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
int main(int argc, char** argv) try {
    if (argc < 3) { puts("test_moss model.safetensors case.safetensors [times]"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: longer than 100 s\n", stderr); std::_Exit(3); }).detach();
    SafeTensors c(argv[2]); auto dims = c.at("latent").dims; const int h = int(dims.at(1)), w = int(dims.at(2)), n = int(c.at("context").dims.at(0)); auto latent = c.floats("latent"), context = c.floats("context"), t = c.floats("time"), want = c.floats("want");
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()}; double t0 = now(); Engine e(q, argv[1], h * w + n); printf("loaded in %.1f s, %.2f GiB of video memory\n", now() - t0, double(e.vram()) / (1 << 30)); fflush(stdout);
    t0 = now(); auto p = e.prompt(context.data(), n, h, w); printf("prompt of %d tokens: %.3f s\n", n, now() - t0); fflush(stdout); e.times(t); std::vector<float> out(want.size());
    for (int i = 0, k = argc > 3 ? atoi(argv[3]) : 3; i < k; i++) { t0 = now(); e.step(latent.data(), p, 0, out.data()); printf("step at %d x %d: %.3f s\n", w * 16, h * 16, now() - t0); fflush(stdout); }
    double d = 0, s = 0, g = 0, x = 0, m = 0; for (size_t i = 0; i < out.size(); i++) { const double a = out[i], b = want[i], e2 = a - b; d += e2 * e2; s += b * b; g += a * a; x += a * b; if (!(std::fabs(e2) <= m)) m = std::fabs(e2); }
    const double cosine = x / std::sqrt(s * g); printf("against the reference: cosine %.6f, rms error %.3f %%, largest difference %.4f\n", cosine, 100 * std::sqrt(d / s), m); return cosine > 0.999 ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
