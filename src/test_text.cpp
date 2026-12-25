// Runs MOSS-Image's prompt reader and compares each token's row with a reference made by tests/text_reference.py.
// Usage: test_text qwen3.5_9b_int8_convrot.safetensors case.safetensors     The case holds: ids [n], want [n][4096].
#include <chrono>
#include <cstdio>
#include "text_qwen35.hpp"
using namespace b4a; using namespace b4a::moss;
int main(int argc, char** argv) try {
    if (argc < 3) { puts("test_text encoder.safetensors case.safetensors"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: longer than 100 s\n", stderr); std::_Exit(3); }).detach();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; SafeTensors c(argv[2]); auto f = c.floats("ids"), want = c.floats("want"); std::vector<int> ids(f.begin(), f.end());
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()}; double t = now(); TextEncoder e(q, argv[1]); printf("loaded in %.1f s, %.2f GiB of video memory\n", now() - t, double(e.vram()) / (1 << 30)); fflush(stdout); std::vector<float> x;
    for (int i = 0; i < 3; i++) { t = now(); x = e.run(ids); printf("%zu tokens: %.3f s\n", ids.size(), now() - t); fflush(stdout); }
    double worst = 1, all = 0; for (size_t r = 0; r < ids.size(); r++) { double a = 0, b = 0, d = 0; for (int k = 0; k < QD; k++) { const double u = x[r * QD + k], v = want.at(r * QD + k); a += u * u; b += v * v; d += u * v; } const double s = d / std::sqrt(a * b); worst = std::min(worst, s); all += s; }
    printf("against the reference: cosine %.5f on average, %.5f for the worst token\n", all / ids.size(), worst); return all / ids.size() > 0.99 ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
