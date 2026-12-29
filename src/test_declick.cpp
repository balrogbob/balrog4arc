// Tests declick_ace.hpp. test_declick: made-up music with known clicks and drums. test_declick IN.wav [OUT.wav]: takes the clicks out of a song (16 bits, two channels, 48,000 per second).
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include "declick_ace.hpp"
using b4a::ace::Declicker;
static int bad = 0; static void check(const char* what, bool ok) { printf("%-76s %s\n", what, ok ? "ok" : "WRONG"); bad += !ok; }
int main(int argc, char** argv) {
    Declicker d; if (argc > 1) {
        std::ifstream f(argv[1], std::ios::binary); std::string s(std::istreambuf_iterator<char>(f), {}); if (s.size() < 44 || s.substr(0, 4) != "RIFF") { puts("not a WAV file"); return 1; } const size_t n = (s.size() - 44) / 4 * 2; std::vector<int16_t> p(n); memcpy(p.data(), &s[44], n * 2); std::vector<float> x(n); for (size_t i = 0; i < n; i++) x[i] = p[i] / 32767.0f;
        const auto t = std::chrono::steady_clock::now(); d.run(x); printf("clicks: %d found, %d taken out, %zu samples of %zu drawn again, %.2f s\n", d.found, d.mended, d.samples, n, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count());
        if (argc > 2) { for (size_t i = 0; i < n; i++) p[i] = int16_t(std::lrint(std::clamp(x[i], -1.0f, 1.0f) * 32767)); memcpy(&s[44], p.data(), n * 2); std::ofstream(argv[2], std::ios::binary).write(s.data(), std::streamsize(s.size())); } return 0; }
    constexpr int R = 48000, N = R * 20; std::mt19937 g(1); std::normal_distribution<float> noise(0, 0.0005f); std::vector<float> clean(N * 2);
    for (int i = 0; i < N; i++) { const double t = double(i) / R; for (int c = 0; c < 2; c++) clean[i * 2 + c] = float(0.2 * std::sin(6.2831853 * 196 * t) + 0.1 * std::sin(6.2831853 * 587.3 * t + c) + 0.04 * std::sin(6.2831853 * 1760 * t)) + noise(g); }
    for (int k = 0; k < 8; k++) for (int i = 0; i < R / 5; i++) clean[(R * (2 * k + 1) + i) * 2] += noise(g) * 400 * std::exp(-i / 1500.0f);  // drums that ring
    auto x = clean; d.run(x); check("drums alone: nothing changes", x == clean && d.found == 0);
    auto dirty = clean; const double at[] = {2.31, 6.02, 9.7, 14.4, 18.05}; for (double t : at) for (int i = -20; i <= 20; i++) for (int c = 0; c < 2; c++) dirty[(size_t(t * R) + i) * 2 + c] += float(0.3 * std::exp(-i * i / 40.0) * (i & 1 ? -1 : 1));
    x = dirty; d.run(x); double before = 0, after = 0; size_t changed = 0; for (size_t i = 0; i < x.size(); i++) { before += std::pow(dirty[i] - clean[i], 2); after += std::pow(x[i] - clean[i], 2); changed += x[i] != dirty[i]; }
    printf("5 clicks: %d found, error %.1f dB lower, %zu of %zu samples changed\n", d.found, 10 * std::log10(before / after), changed, x.size()); check("each click is found and drawn again, 25 dB closer to the clean sound", d.found == 5 && d.mended == 5 && after < before / 316); check("nothing else changes: under 0.1 % of the samples", changed <= d.samples && changed < x.size() / 1000);
    dirty = clean; for (double t = 0.55; t < 19; t += 0.25) dirty[size_t(t * R) * 2] += 0.4f; x = dirty; d.run(x); check("ticks in a rhythm stay", x == dirty && d.found > 20);
    dirty = clean; for (int k = 0; k < 6; k++) dirty[size_t((5.2 + k * 0.2) * R) * 2] += 0.4f; x = dirty; d.run(x); check("a group of ticks stays", x == dirty && d.found == 6 && d.mended == 0);
    x.assign(N * 2, 0.0f); d.run(x); check("silence stays silent", d.found == 0 && x == std::vector<float>(N * 2, 0.0f)); x.resize(100); d.run(x); puts(bad ? "FAILED" : "all right"); return bad != 0; }
