// Checks the networks of cpu_video.hpp against reference results made by tests/video_reference.py.
// Usage: test_video_cpu words|sound|picture|upscale weights.safetensors case.safetensors
#include <chrono>
#include <cstdio>
#include "cpu_video.hpp"
#include "tokens_gemma.hpp"
using namespace b4a; using namespace b4a::video::cpu;
int main(int argc, char** argv) try {
    if (argc < 4) { puts("test_video_cpu words|sound|picture|upscale weights.safetensors case.safetensors"); return 2; }
    auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; SafeTensors c(argv[3]); const std::string what = argv[1];
    if (what == "words") { SafeTensors f(argv[2]); const double t = now(); b4a::video::GemmaTokens g(f); const double loaded = now(); int bad = 0, n = 0; for (; c.find("text" + std::to_string(n)); n++) { const std::string k = std::to_string(n); const auto b = c.bytes("text" + k); const auto want = c.floats("ids" + k); const auto got = g.split(std::string(b.begin(), b.end())); bool same = got.size() == want.size(); for (size_t i = 0; same && i < got.size(); i++) same = got[i] == int(want[i]); if (!same) { bad++; printf("text %d differs: %zu pieces, not %zu\n", n, got.size(), want.size()); } } printf("words: loaded in %.2f s, split in %.3f s, %d of %d texts differ\n", loaded - t, now() - loaded, bad, n); return bad ? 1 : 0; }
    const auto x = c.floats("x"), want = c.floats("want"); const auto d = c.at("x").dims; Threads th; std::vector<float> y; double t = now(), loaded;
    if (what == "sound") { SoundDecoder n(th, argv[2]); loaded = now(); y = n.decode(x.data(), d[0]); }
    else if (what == "picture") { PictureEncoder n(th, argv[2]); loaded = now(); y = n.encode(x.data(), d[0] / 32, d[1] / 32); }
    else if (what == "upscale") { Upscaler n(th, argv[2]); loaded = now(); y = n.grow(x.data(), d[0], d[1], d[2]); }
    else throw std::runtime_error("unknown part: " + what);
    const double end = now(); if (y.size() != want.size()) throw std::runtime_error("got " + std::to_string(y.size()) + " values, not " + std::to_string(want.size())); double e = 0, w = 0; for (size_t i = 0; i < y.size(); i++) { e += (double(y[i]) - want[i]) * (double(y[i]) - want[i]); w += double(want[i]) * want[i]; }
    const double r = std::sqrt(e / w); printf("%s: loaded in %.2f s, ran in %.2f s, off by %.2e of its size\n", what.c_str(), loaded - t, end - loaded, r); return r < 2e-3 ? 0 : 1;
} catch (const std::exception& e) { fprintf(stderr, "error: %s\n", e.what()); return 1; }
