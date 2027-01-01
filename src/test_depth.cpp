// Compares Depth Anything 3 with its reference (fp32). Usage: test_depth MODEL FOLDER H W, with FOLDER/d_x.bin [H][W][3], d_rows.bin, d_far.bin and d_sky.bin as float32; and FOLDER/d_rgb.bin, a picture of 1024 x 768 as bytes, whose map goes to FOLDER/d_map.bin
#include <chrono>
#include <cstdio>
#include "engine_depth.hpp"
using namespace b4a;
template <class T> std::vector<T> load(const std::string& p) { std::ifstream f(p, std::ios::binary); std::vector<char> b((std::istreambuf_iterator<char>(f)), {}); std::vector<T> v(b.size() / sizeof(T)); std::memcpy(v.data(), b.data(), v.size() * sizeof(T)); return v; }
void off(const char* what, const std::vector<float>& a, const std::vector<float>& b) { if (a.size() != b.size() || a.empty()) { printf("%-8s DIFFERENT SIZES %zu %zu\n", what, a.size(), b.size()); return; } double d = 0, n = 0, top = 0; for (size_t i = 0; i < a.size(); i++) { const double e = a[i] - b[i]; d += e * e; n += double(b[i]) * b[i]; top = std::max(top, std::abs(e)); } printf("%-8s off by %.4f %% (largest single difference %.4f)\n", what, 100 * std::sqrt(d / std::max(n, 1e-30)), top); }
int main(int c, char** v) try {
    if (c < 5) return 2; std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(60)); fputs("stopped: over the time limit\n", stderr); std::_Exit(3); }).detach(); const std::string d = std::string(v[2]) + "/"; const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double t = now(); depth::Depth e(moss::open_unit(), v[1]); printf("loaded in %.2f s, %.2f GiB\n", now() - t, double(e.vram()) / (1 << 30)); e.keep = true; std::vector<float> away, sky; const auto x = load<float>(d + "d_x.bin"); e.look(x, std::stoi(v[3]), std::stoi(v[4]), away, sky); off("rows", e.rows, load<float>(d + "d_rows.bin")); off("depth", away, load<float>(d + "d_far.bin")); off("sky", sky, load<float>(d + "d_sky.bin")); e.keep = false;
    const auto rgb = load<uint8_t>(d + "d_rgb.bin"); std::vector<uint8_t> m; for (int i = 0; i < 3; i++) { t = now(); m = e.map(rgb.data(), 768, 1024); printf("a map: %.3f s\n", now() - t); } std::ofstream(d + "d_map.bin", std::ios::binary).write(reinterpret_cast<const char*>(m.data()), m.size()); return 0;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
