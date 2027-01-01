// Compares FILM with its reference (fp32). Usage: test_film MODEL FOLDER H W, with FOLDER/a.bin and b.bin, two frames as bytes, and there.bin and back.bin, the flows [H][W][2] as float32, and mid.bin, the picture between them as float32 [H][W][3]. Ours goes to FOLDER/mid_ours.bin as bytes.
#include <chrono>
#include <cstdio>
#include "engine_film.hpp"
using namespace b4a;
template <class T> std::vector<T> load(const std::string& p) { std::ifstream f(p, std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {}); std::vector<T> v(b.size() / sizeof(T)); std::memcpy(v.data(), b.data(), v.size() * sizeof(T)); return v; }
void off(const char* what, const std::vector<float>& a, const std::vector<float>& b) { if (a.size() != b.size() || a.empty()) { printf("%-8s DIFFERENT SIZES %zu %zu\n", what, a.size(), b.size()); return; } double d = 0, n = 0, top = 0; for (size_t i = 0; i < a.size(); i++) { const double e = a[i] - b[i]; d += e * e; n += double(b[i]) * b[i]; top = std::max(top, std::abs(e)); } printf("%-8s off by %.4f %% (largest single difference %.4f)\n", what, 100 * std::sqrt(d / std::max(n, 1e-30)), top); }
int main(int c, char** v) try {
    if (c < 5) return 2; std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(60)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach(); const std::string d = std::string(v[2]) + "/"; const int h = std::stoi(v[3]), w = std::stoi(v[4]); const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t = now(); film::Film e(moss::open_unit(), v[1]); printf("loaded in %.2f s\n", now() - t); const auto a = load<uint8_t>(d + "a.bin"), b = load<uint8_t>(d + "b.bin"); std::vector<uint8_t> m;
    e.next(a.data(), h, w); for (int i = 0; i < 4; i++) { t = now(); e.next(((i & 1) ? a : b).data(), h, w); const double s = now(); m = e.between(0.5f); const double u = now(); e.between(0.25f); printf("reading a frame %.3f s, the movement and a picture %.3f s, another picture %.3f s, %.2f GiB\n", s - t, u - s, now() - u, double(e.vram()) / (1 << 30)); }
    e.forget(); e.next(a.data(), h, w); e.next(b.data(), h, w); m = e.between(0.5f); off("there", e.flow(false), load<float>(d + "there.bin")); off("back", e.flow(true), load<float>(d + "back.bin")); std::vector<float> f(m.size()); for (size_t i = 0; i < m.size(); i++) f[i] = m[i] / 255.0f; off("picture", f, load<float>(d + "mid.bin"));
    std::ofstream(d + "mid_ours.bin", std::ios::binary).write(reinterpret_cast<const char*>(m.data()), m.size()); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
