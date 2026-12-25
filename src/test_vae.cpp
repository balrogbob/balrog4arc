// Turns a latent picture into pixels and compares them with a reference made by tests/vae_reference.py.
// Usage: test_vae flux2-vae.safetensors case.safetensors [out.ppm]     The case holds: latent [128][h][w], want [16 h][16 w][3] in 0 .. 255.
#include <chrono>
#include <cstdio>
#include "vae_flux2.hpp"
using namespace b4a; using namespace b4a::moss;
int main(int argc, char** argv) try {
    if (argc < 3) { puts("test_vae flux2-vae.safetensors case.safetensors [out.ppm]"); return 2; }
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(60)); fputs("stopped: longer than 60 s\n", stderr); std::_Exit(3); }).detach();
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; SafeTensors c(argv[2]); const int h = int(c.at("latent").dims.at(1)), w = int(c.at("latent").dims.at(2)); auto z = c.floats("latent"), want = c.floats("want");
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()}; double t = now(); Decoder d(q, argv[1]); printf("loaded in %.2f s, %.2f GiB of video memory\n", now() - t, double(d.vram()) / (1 << 30)); std::vector<uint8_t> p;
    for (int i = 0; i < 3; i++) { t = now(); p = d.decode(z.data(), h, w); printf("%d x %d pixels: %.3f s\n", w * 16, h * 16, now() - t); fflush(stdout); }
    double s = 0, m = 0; for (size_t i = 0; i < p.size(); i++) { const double e = std::fabs(p[i] - want.at(i)); s += e * e; m = std::max(m, e); } s = std::sqrt(s / p.size()); printf("against the reference: rms %.3f of 255, largest %.1f; largest value inside %.0f\n", s, m, d.top);
    if (argc > 3) { std::ofstream o(argv[3], std::ios::binary); o << "P6\n" << w * 16 << " " << h * 16 << "\n255\n"; o.write(reinterpret_cast<char*>(p.data()), std::streamsize(p.size())); }
    return s < 1.0 ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
