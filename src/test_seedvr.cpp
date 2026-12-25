// Runs SeedVR2's encoder, transformer and decoder on a case made by tests/seedvr_reference.py and compares each with the reference.
// Usage: test_seedvr model.safetensors vae.safetensors case.safetensors [vae]     With "vae" the transformer is left out.
// Its limit is 6 %: 8-bit inputs alone move the result by 4.9 % (seedvr_reference.py --compare).
#include <chrono>
#include <cstdio>
#include "engine_seedvr.hpp"
#include "vae_seedvr.hpp"
using namespace b4a; using namespace b4a::moss;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double compare(const char* what, const std::vector<float>& a, const std::vector<float>& b) { double d = 0, s = 0, g = 0, x = 0, m = 0; if (a.size() != b.size()) throw std::runtime_error("sizes differ"); for (size_t i = 0; i < a.size(); i++) { const double e = double(a[i]) - b[i]; d += e * e; s += double(b[i]) * b[i]; g += double(a[i]) * a[i]; x += double(a[i]) * b[i]; m = std::max(m, std::fabs(e)); }
    const double r = std::sqrt(d / s); printf("%s: cosine %.6f, rms error %.3f %% (%.5f), largest difference %.4f\n", what, x / std::sqrt(s * g), 100 * r, std::sqrt(d / a.size()), m); fflush(stdout); return r; }
int main(int argc, char** argv) try {
    if (argc < 4) { puts("test_seedvr model.safetensors vae.safetensors case.safetensors [vae]"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(100)); fputs("stopped: longer than 100 s\n", stderr); std::_Exit(3); }).detach();
    SafeTensors c(argv[3]); const int h = int(c.at("latent").dims.at(1)), w = int(c.at("latent").dims.at(2)), H = h * 8, W = w * 8; const auto pic = c.floats("picture"), latent = c.floats("latent"); std::vector<float> rgb(pic.size()); for (int k = 0; k < 3; k++) for (int i = 0; i < H * W; i++) rgb[size_t(i) * 3 + k] = pic[size_t(k) * H * W + i];
    sycl::queue q = open_unit(); double t; bool good = true;
    { t = now(); SeedEncoder e(q, argv[2]); printf("encoder loaded in %.2f s, %.2f GiB\n", now() - t, double(e.vram()) / (1 << 30)); std::vector<float> l; for (int i = 0; i < 2; i++) { t = now(); l = e.encode(rgb.data(), h, w); printf("%d x %d encoded: %.3f s\n", W, H, now() - t); } good &= compare("encoder", l, latent) < 0.02; printf("largest value inside %.0f\n", e.top); }
    { t = now(); SeedDecoder d(q, argv[2]); printf("decoder loaded in %.2f s, %.2f GiB\n", now() - t, double(d.vram()) / (1 << 30)); for (const char* n : {"plain", "pixels"}) { const auto in = c.floats(n[1] == 'l' ? "latent" : "end"), want = c.floats(n); std::vector<float> got(want.size()); t = now(); d.decode(in.data(), h, w, [&](int y, const float* r) { for (int x = 0; x < W; x++) for (int k = 0; k < 3; k++) got[(size_t(k) * H + y) * W + x] = r[x * 3 + k]; }); printf("%d x %d decoded: %.3f s\n", W, H, now() - t); good &= compare("decoder", got, want) < 0.02; } printf("largest value inside %.0f\n", d.top); }
    if (argc < 5) { t = now(); SeedEngine e(q, argv[1]); printf("model loaded in %.1f s, %.2f GiB\n", now() - t, double(e.vram()) / (1 << 30)); fflush(stdout); const auto noise = c.floats("noise"), end = c.floats("end"); std::vector<float> o; for (int i = 0; i < 2; i++) { t = now(); o = e.run(latent.data(), noise.data(), h, w); printf("%d x %d enlarged: %.3f s\n", W, H, now() - t); fflush(stdout); } good &= compare("transformer", o, end) < 0.06; }
    puts(good ? "all right" : "WRONG"); return good ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
