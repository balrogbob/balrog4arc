// Turns a latent picture into pixels, and with one in the case also a picture into a latent one, and compares them with a reference made by tests/vae_reference.py.
// Usage: test_vae flux2-vae.safetensors case.safetensors [out.ppm]     The case holds: latent [128][h][w], want [16 h][16 w][3] in 0 .. 255; perhaps rgb [16 h][16 w][3], encoded [128][h][w].
#include <chrono>
#include <cstdio>
#include "vae_flux2.hpp"
using namespace b4a; using namespace b4a::moss;
int main(int argc, char** argv) try {
    if (argc < 3) { puts("test_vae flux2-vae.safetensors case.safetensors [out.ppm]"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(60)); fputs("stopped: longer than 60 s\n", stderr); std::_Exit(3); }).detach();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; SafeTensors c(argv[2]); const int h = int(c.at("latent").dims.at(1)), w = int(c.at("latent").dims.at(2)); auto z = c.floats("latent"), want = c.floats("want");
    sycl::queue q = open_unit(); double t = now(); Decoder d(q, argv[1]); printf("loaded in %.2f s, %.2f GiB of video memory\n", now() - t, double(d.vram()) / (1 << 30)); std::vector<uint8_t> p;
    for (int i = 0; i < 3; i++) { t = now(); p = d.decode(z.data(), h, w); printf("%d x %d pixels: %.3f s\n", w * 16, h * 16, now() - t); fflush(stdout); }
    double s = 0, m = 0; for (size_t i = 0; i < p.size(); i++) { const double e = std::fabs(p[i] - want.at(i)); s += e * e; m = std::max(m, e); } s = std::sqrt(s / p.size()); printf("against the reference: rms %.3f of 255, largest %.1f; largest value inside %.0f\n", s, m, d.top);
    if (c.find("rgb")) { const auto from = c.floats("rgb"), to = c.floats("encoded"); const int H = int(c.at("encoded").dims.at(1)), W = int(c.at("encoded").dims.at(2)); std::vector<uint8_t> px(from.begin(), from.end()); t = now(); Encoder e(q, argv[1]); printf("encoder loaded in %.2f s, %.2f GiB\n", now() - t, double(e.vram()) / (1 << 30)); std::vector<float> l;
        for (int i = 0; i < 3; i++) { t = now(); l = e.encode(px.data(), H, W); printf("%d x %d pixels encoded: %.3f s\n", W * 16, H * 16, now() - t); fflush(stdout); } double d2 = 0, w2 = 0; for (size_t i = 0; i < l.size(); i++) { d2 += (l[i] - to.at(i)) * (l[i] - to.at(i)); w2 += to[i] * to[i]; } printf("against the reference: rms %.5f where the values have %.3f; largest value inside %.0f\n", std::sqrt(d2 / l.size()), std::sqrt(w2 / l.size()), e.top); if (!(d2 < w2 * 1e-3)) s = 9; }
    if (argc > 3) { std::ofstream o(argv[3], std::ios::binary); o << "P6\n" << w * 16 << " " << h * 16 << "\n255\n"; o.write(reinterpret_cast<char*>(p.data()), std::streamsize(p.size())); }
    return s < 1.0 ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
