// The CPU versions of MOSS-Image's parts against the references of tests/moss_reference.py, text_reference.py and vae_reference.py.
// Usage: test_moss_cpu model|text|vae FILE CASE [threads]          Compare
//        test_moss_cpu speed MODEL WIDTH [threads]                 Time one step of a square picture, the first 6 blocks counted 7 times
#include <chrono>
#include <cstdio>
#include "engine_moss_cpu.hpp"
using namespace b4a; using namespace b4a::moss;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int compare(const std::vector<float>& a, const std::vector<float>& b, double limit) {
    if (a.size() != b.size()) throw std::runtime_error("the sizes differ"); double d = 0, s = 0, g = 0, x = 0, m = 0; for (size_t i = 0; i < a.size(); i++) { const double u = a[i], v = b[i], e = u - v; d += e * e; s += v * v; g += u * u; x += u * v; if (!(std::fabs(e) <= m)) m = std::fabs(e); }
    const double c = x / std::sqrt(s * g); printf("against the reference: cosine %.6f, rms error %.3f %%, largest difference %.4f\n", c, 100 * std::sqrt(d / s), m); return c > limit ? 0 : 1; }
int main(int argc, char** argv) try {
    if (argc < 4) { puts("test_moss_cpu model|text|vae FILE CASE [threads]   or   test_moss_cpu speed MODEL WIDTH [threads]"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: longer than 100 s\n", stderr); std::_Exit(3); }).detach();
    const std::string what = argv[1]; moss::cpu::Threads th(argc > 4 ? atoi(argv[4]) : 0); printf("%d threads, %s\n", th.size(), b4a::cpu::isa() == b4a::cpu::Isa::Vnni ? "VNNI" : "AVX2"); double t = now(); auto lap = [&](const char* s) { const double n = now(); printf("%s: %.3f s\n", s, n - t); fflush(stdout); t = now(); };
    if (what == "speed") { const int s = atoi(argv[3]) / 16, n = 64; moss::cpu::Engine e(th, argv[2], s * s + n); lap("loaded"); std::vector<float> c(size_t(n) * 4096), x(size_t(128) * s * s), o(x.size()); for (size_t i = 0; i < c.size(); i++) c[i] = std::sin(float(i) * 0.7f); for (size_t i = 0; i < x.size(); i++) x[i] = std::sin(float(i) * 1.3f);
        auto p = e.prompt(c.data(), n, s, s); lap("prompt"); e.times({0.7f}); lap("times"); for (int i = 0; i < 2; i++) { e.spent[0] = e.spent[1] = 0; e.step(x.data(), p, 0, o.data()); lap("one step"); printf("  int8 products %.2f s, %.2f T multiplications/s; attention %.2f s\n", e.spent[0], 42e-12 * (s * s + n) * (3072.0 * (9216 + 3072 + 16384) + 3072.0 * 8192) / e.spent[0], e.spent[1]); fflush(stdout); if (e.spent[0] > 25) break; } return 0; }
    SafeTensors c(argv[3]); auto want = c.floats("want");
    if (what == "model") { auto d = c.at("latent").dims; const int h = int(d.at(1)), w = int(d.at(2)), n = int(c.at("context").dims.at(0)); moss::cpu::Engine e(th, argv[2], h * w + n); lap("loaded"); auto p = e.prompt(c.floats("context").data(), n, h, w); lap("prompt"); e.times(c.floats("time")); std::vector<float> o(want.size()); auto l = c.floats("latent"); for (int i = 0; i < 2; i++) { e.step(l.data(), p, 0, o.data()); lap("step"); } return compare(o, want, 0.998); }
    if (what == "text") { auto f = c.floats("ids"); moss::cpu::TextEncoder e(th, argv[2]); lap("loaded"); std::vector<int> ids(f.begin(), f.end()); auto x = e.run(ids); lap("prompt"); x = e.run(ids); lap("prompt"); return compare(x, want, 0.99); }
    if (what == "encoder") { auto d = c.at("encoded").dims; const auto from = c.floats("rgb"); std::vector<uint8_t> px(from.begin(), from.end()); moss::cpu::Encoder e(th, argv[2]); lap("loaded"); auto l = e.encode(px.data(), int(d.at(1)), int(d.at(2))); lap("encoded"); return compare(l, c.floats("encoded"), 0.999); }
    if (what == "vae") { auto d = c.at("latent").dims; moss::cpu::Decoder e(th, argv[2]); lap("loaded"); auto p = e.decode(c.floats("latent").data(), int(d.at(1)), int(d.at(2))); lap("decoded"); return compare(std::vector<float>(p.begin(), p.end()), want, 0.999); }
    return 2;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
