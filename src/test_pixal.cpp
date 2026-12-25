// Runs the parts of the 3D engine on cases made by tests/pixal_reference.py and compares each with the reference.
// Usage: test_pixal eyes dino_naf.safetensors eyes.safetensors
//        test_pixal decode shape_vae.safetensors texture_vae.safetensors latents.safetensors decode.safetensors
//        test_pixal flow pixal3d.safetensors eyes.safetensors flow.safetensors [structure_model | img2shape_512 | img2shape | shape2txt | speed TOKENS]
#include <chrono>
#include <cstdio>
#include <random>
#include "eyes_pixal.hpp"
#include "decode_pixal.hpp"
using namespace b4a; using namespace b4a::pixal;
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static bool good = true;
static void compare(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, double limit) { double d = 0, s = 0, g = 0, x = 0, m = 0; if (a.size() != b.size()) throw std::runtime_error(what + ": sizes differ"); for (size_t i = 0; i < a.size(); i++) { const double e = double(a[i]) - b[i]; d += e * e; s += double(b[i]) * b[i]; g += double(a[i]) * a[i]; x += double(a[i]) * b[i]; m = std::max(m, std::fabs(e)); }
    const double r = std::sqrt(d / s); const bool ok = r < limit; good &= ok; printf("  %-34s cosine %.6f, rms error %6.3f %%, largest difference %.4f  %s\n", what.c_str(), x / std::sqrt(s * g), 100 * r, m, ok ? "ok" : "WRONG"); fflush(stdout); }
static std::vector<Spot> spots(const SafeTensors& f, const std::string& n) { auto& t = f.at(n); std::vector<Spot> o(t.dims.at(0)); std::vector<int64_t> v(o.size() * 3); f.read(t, v.data(), 0, t.bytes); for (size_t i = 0; i < o.size(); i++) o[i] = {int(v[i * 3]), int(v[i * 3 + 1]), int(v[i * 3 + 2])}; return o; }
static std::vector<Spot> cube(int R) { std::vector<Spot> o; for (int x = 0; x < R; x++) for (int y = 0; y < R; y++) for (int z = 0; z < R; z++) o.push_back({x, y, z}); return o; }

static void flow(int argc, char** argv) {
    if (argc < 5) throw std::runtime_error("flow needs three files"); sycl::queue q = open_unit(); SafeTensors e(argv[3]), c(argv[4]); const std::string only = argc > 5 ? argv[5] : ""; const bool speed = only == "speed";
    for (const char* n : {"structure_model", "img2shape_512", "img2shape", "shape2txt"}) { const std::string s = n; if (speed ? s != "img2shape" : !only.empty() && s != only) continue; const bool big = s == "img2shape" || s == "shape2txt"; double t = now();
        Flow m(q, argv[2], s, e.floats(big ? "global_1024" : "global_512")); printf("%s loaded in %.1f s, %.2f GiB\n", n, now() - t, double(m.vram()) / (1 << 30)); fflush(stdout);
        if (speed) { const int T = std::stoi(argv[6]); std::vector<Spot> at; for (int i = 0; i < T; i++) at.push_back({i / 1024 % 64, i / 32 % 32, i % 32}); std::vector<float> p(size_t(T) * m.proj_n, 0.5f), x(size_t(T) * m.in_n, 0.1f); m.place(at, p); m.time(0.5); for (int i = 0; i < 2; i++) { t = now(); m.run(x, false, {}, 4); printf("%d tokens: %.3f s for 4 blocks, so %.2f s a pass; %.2f GiB\n", T, now() - t, (now() - t) * 7.5, double(m.vram()) / (1 << 30)); fflush(stdout); } return; }
        const auto at = s == "structure_model" ? cube(16) : spots(e, big ? "coords_64" : "coords_32"); m.place(at, e.floats(s == "structure_model" ? "ss" : s == "shape2txt" ? "colour_1024" : big ? "shape_1024" : "shape_512")); m.time(0.8); const auto x = c.floats(s + ".in");
        compare("after one block", m.run(x, false, {}, 1), c.floats(s + ".one"), 0.03); t = now(); const auto y = m.run(x, false); printf("  %zu tokens in %.3f s\n", at.size(), now() - t); compare("after all 30", y, c.floats(s + ".out"), 0.08); compare("without pictures", m.run(x, true), c.floats(s + ".none"), 0.08); }
}
static void eyes(int argc, char** argv) {
    if (argc < 4) throw std::runtime_error("eyes needs two files"); sycl::queue q = open_unit(); SafeTensors c(argv[3]); double t = now(); Eyes e(q, argv[2]); printf("eyes loaded in %.1f s, %.2f GiB\n", now() - t, double(e.vram()) / (1 << 30)); std::vector<uint8_t> v(4 * 1024 * 1024 * 3); auto& tv = c.at("views"); c.read(tv, v.data(), 0, tv.bytes);
    std::vector<std::vector<float>> big(4, std::vector<float>(1024 * 1024 * 3)), small(4, std::vector<float>(512 * 512 * 3, 0.0f)); for (int k = 0; k < 4; k++) for (int y = 0; y < 1024; y++) for (int x = 0; x < 1024; x++) for (int a = 0; a < 3; a++) { const float f = v[((size_t(k) * 1024 + y) * 1024 + x) * 3 + a] / 255.0f; big[k][(size_t(y) * 1024 + x) * 3 + a] = f; small[k][(size_t(y / 2) * 512 + x / 2) * 3 + a] += f / 4; }
    const std::vector<int> round = {0, 3, 2, 1}; const auto full = cube(16), a = spots(c, "coords_32"), b = spots(c, "coords_64"); std::vector<float> sum; { const auto r = c.floats("rows_512"); compare("one picture's rows, 512", e.read(small[0], 512), std::vector<float>(r.begin(), r.begin() + 1029 * 1024), 0.03); }
    for (int pass = 0; pass < 2; pass++) { t = now(); std::vector<Eyes::Look> l = {{&full, 16, 0, {}}, {&a, 32, 512, {}}}; e.see(small, round, 512, l, sum); printf("  four pictures of 512: %.2f s\n", now() - t); if (pass) { compare("summary, 512", sum, c.floats("global_512"), 0.03); compare("points of 16", l[0].out, c.floats("ss"), 0.03); compare("points of 32, sharpened", l[1].out, c.floats("shape_512"), 0.03); }
        t = now(); l = {{&b, 64, 512, {}}, {&b, 64, 1024, {}}}; e.see(big, round, 1024, l, sum); printf("  four pictures of 1024: %.2f s\n", now() - t); if (pass) { compare("summary, 1024", sum, c.floats("global_1024"), 0.03); compare("points of 64, sharpened to 512", l[0].out, c.floats("shape_1024"), 0.03); compare("points of 64, sharpened to 1024", l[1].out, c.floats("colour_1024"), 0.03); } }
}
static void decode(int argc, char** argv) {
    if (argc < 6) throw std::runtime_error("decode needs four files"); sycl::queue q = open_unit(); SafeTensors l(argv[4]), c(argv[5]); double t = now();
    { Structure d(q, argv[2]); const auto z = l.floats("structure"); std::vector<float> x(z.size()); for (int i = 0; i < 4096; i++) for (int k = 0; k < 8; k++) x[i * 8 + k] = z[k * 4096 + i]; const auto o = d.decode(x); printf("structure in %.2f s with loading, %.2f GiB\n", now() - t, double(d.vram()) / (1 << 30)); compare("structure", o, c.floats("structure"), 0.02); }
    auto& tc = l.at("coords"); std::vector<int> v(tc.count()); l.read(tc, v.data(), 0, tc.bytes); std::vector<Spot> at; for (size_t i = 0; i < v.size(); i += 3) at.push_back({v[i], v[i + 1], v[i + 2]}); const Voxels in = Voxels::from(at); Voxels fine; std::vector<std::vector<uint8_t>> subs;
    auto& tf = c.at("fine"); std::vector<int> f(tf.count()); c.read(tf, f.data(), 0, tf.bytes); std::vector<std::pair<uint64_t, size_t>> order; for (size_t i = 0; i < f.size(); i += 3) order.push_back({Voxels::of(f[i], f[i + 1], f[i + 2]), i / 3}); std::sort(order.begin(), order.end());
    for (int k = 0; k < 2; k++) { t = now(); Fine d(q, argv[k ? 3 : 2], k ? "txt_dec." : "shape_dec."); const double loaded = now() - t; t = now(); const auto o = d.decode(l.floats(k ? "colour" : "shape"), in, subs, fine); printf("%s: loaded in %.2f s, %zu voxels in %.2f s, %.2f GiB\n", k ? "colour" : "shape", loaded, fine.size(), now() - t, double(d.vram()) / (1 << 30));
        // Both lists are sorted; a few voxels may exist in only one, where the network was undecided.
        const auto want = c.floats(k ? "colour" : "shape"); const size_t C = d.channels; std::vector<float> a, b; size_t i = 0, both = 0; for (auto& p : order) { while (i < fine.size() && fine.key[i] < p.first) i++; if (i < fine.size() && fine.key[i] == p.first) { both++; a.insert(a.end(), &o[i * C], &o[i * C] + C); b.insert(b.end(), &want[p.second * C], &want[p.second * C] + C); } }
        printf("  voxels: %zu here, %zu in the reference, %zu in both\n", fine.size(), order.size(), both); good &= both > 0.99 * order.size(); if (both) compare(k ? "colour" : "shape", a, b, 0.05); }
}
int main(int argc, char** argv) try {
    std::thread([] { std::this_thread::sleep_for(std::chrono::seconds(170)); fputs("stopped: longer than 170 s\n", stderr); std::_Exit(3); }).detach(); const std::string what = argc > 1 ? argv[1] : "";
    if (what == "flow") flow(argc, argv); else if (what == "decode") decode(argc, argv); else if (what == "eyes") eyes(argc, argv); else { puts("see the head of test_pixal.cpp"); return 2; }
    puts(good ? "all right" : "WRONG"); return good ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
