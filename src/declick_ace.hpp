// Takes clicks out of a finished song. ACE-Step's fast model now and then writes a lone spike of less than a millisecond, also in its authors' 32-bit code. Only the samples
// of the spike are drawn again, from the sound on both sides of it; every other sample stays as it was, to the bit.
// A spike: half a millisecond whose highs (above 9.5 kHz) stand 4.5 times above all that lies 2 to 12 ms before and after it. A drum or a plucked string rings on, so it does not count.
// Ticks that come in groups, or often in the whole song, are part of the music and stay.
// Drawing again: a linear predictor learned on both sides, and the samples it finds least surprising (Janssen, Veldhuis and Vries 1986). The code is our own.
#pragma once
#include <algorithm>
#include <cmath>
#include <thread>
#include <vector>

namespace b4a::ace {
class Declicker {
public:
    int found = 0, mended = 0; size_t samples = 0;  // of the last song
    void run(std::vector<float>& sound, int channels = 2, int rate = 48000) {
        found = mended = 0; samples = 0; const size_t n = sound.size() / channels; if (n < size_t(rate) / 4) return;
        std::vector<std::vector<float>> x(channels); std::vector<std::vector<Spot>> spots(channels); std::vector<std::thread> t;
        for (int c = 0; c < channels; c++) t.emplace_back([&, c] { x[c].resize(n); for (size_t i = 0; i < n; i++) x[c][i] = sound[i * channels + c]; spots[c] = find(x[c], rate); }); for (auto& h : t) h.join();
        std::vector<double> at; for (auto& s : spots) for (auto& k : s) at.push_back(double(k.from) / rate); std::sort(at.begin(), at.end()); at.erase(std::unique(at.begin(), at.end(), [](double a, double b) { return b - a < 0.005; }), at.end());  // both channels at once: one click
        found = int(at.size()); if (found > std::max(4.0, OFTEN * double(n) / rate)) return;
        auto crowded = [&](double s) { return std::count_if(at.begin(), at.end(), [&](double v) { return std::fabs(v - s) < 2; }) > 4; }; for (double s : at) mended += !crowded(s);
        for (int c = 0; c < channels; c++) for (int turn = 0; turn < 3 && !spots[c].empty(); turn++) {  // again, because of two close together the smaller one is seen only when the larger is gone
            bool more = false; for (auto& s : spots[c]) if (!crowded(double(s.from) / rate)) { const auto y = again(x[c], s.from, s.to); std::copy(y.begin(), y.end(), x[c].begin() + s.from); for (size_t i = s.from; i < s.to; i++) sound[i * channels + c] = y[i - s.from]; samples += s.to - s.from; more = true; }
            if (!more) break; spots[c] = find(x[c], rate); }
    }
private:
    struct Spot { size_t from, to; };
    static constexpr double OFTEN = 0.4; static constexpr int HALF = 31, ORDER = 40, SIDE = 960;  // OFTEN: so many each second are music
    static std::vector<float> highs(const std::vector<float>& x, int rate) {
        float k[HALF + 1]; const double f = 9500.0 / rate, pi = 3.14159265358979; double sum = 0; for (int i = 0; i <= HALF; i++) { const double w = 0.42 + 0.5 * std::cos(pi * i / (HALF + 1)) + 0.08 * std::cos(2 * pi * i / (HALF + 1)); k[i] = float((i ? std::sin(2 * pi * f * i) / (pi * i) : 2 * f) * w); sum += i ? 2 * k[i] : k[i]; }
        for (int i = 0; i <= HALF; i++) k[i] = float((i ? 0 : 1) - k[i] / sum); std::vector<float> h(x.size(), 0.0f); for (size_t t = HALF; t + HALF < x.size(); t++) { float s = k[0] * x[t]; for (int i = 1; i <= HALF; i++) s += k[i] * (x[t - i] + x[t + i]); h[t] = s; } return h; }
    static std::vector<Spot> find(const std::vector<float>& x, int rate) {
        const auto h = highs(x, rate); const size_t w = size_t(rate / 2000), m = h.size() / w; std::vector<float> e(m); for (size_t i = 0; i < m; i++) { float s = 0; for (size_t k = 0; k < w; k++) s += h[i * w + k] * h[i * w + k]; e[i] = std::sqrt(s / float(w)) + 2e-5f; }
        std::vector<Spot> out; const auto top = [&](size_t a, size_t b) { float s = 0; for (size_t i = a; i < b; i++) s = std::max(s, std::fabs(h[i])); return s; };
        for (size_t i = 25; i + 25 < m; i++) { float side = 0; for (size_t k = 4; k <= 24; k++) side = std::max({side, e[i - k], e[i + k]}); if (e[i] <= 4.5f * side || (!out.empty() && i * w < out.back().to + w)) continue;
            size_t p = (i - 3) * w; for (size_t k = p; k < (i + 4) * w; k++) if (std::fabs(h[k]) > std::fabs(h[p])) p = k; const float least = std::max(0.08f * std::fabs(h[p]), 3 * side); size_t u = p, v = p; while (u > p - 48 && top(u - 8, u) > least) u -= 4; while (v < p + 48 && top(v + 1, v + 9) > least) v += 4;
            out.push_back({u - 6, v + 7}); }
        return out; }
    // a s = b for a symmetric matrix of n x n, positive after a little is added to its diagonal
    static std::vector<double> solve(std::vector<double> a, std::vector<double> b, int n, double little) {
        double t = 0; for (int i = 0; i < n; i++) t = std::max(t, a[i * n + i]); for (int i = 0; i < n; i++) a[i * n + i] += t * little + 1e-30;
        for (int i = 0; i < n; i++) for (int j = 0; j <= i; j++) { double s = a[i * n + j]; for (int k = 0; k < j; k++) s -= a[i * n + k] * a[j * n + k]; a[i * n + j] = i == j ? std::sqrt(std::max(s, 1e-30)) : s / a[j * n + j]; }
        for (int i = 0; i < n; i++) { for (int k = 0; k < i; k++) b[i] -= a[i * n + k] * b[k]; b[i] /= a[i * n + i]; } for (int i = n; i-- > 0;) { for (int k = i + 1; k < n; k++) b[i] -= a[k * n + i] * b[k]; b[i] /= a[i * n + i]; } return b; }
    static std::vector<float> again(const std::vector<float>& x, size_t from, size_t to) {
        const size_t lo = from > SIDE ? from - SIDE : 0, hi = std::min(x.size(), to + SIDE); std::vector<double> s(x.begin() + lo, x.begin() + hi); const int n = int(s.size()), i = int(from - lo), j = int(to - lo), m = j - i;
        for (int k = i; k < j; k++) s[k] = s[i - 1] + (s[j] - s[i - 1]) * (k - i + 1) / (m + 1);
        for (int turn = 0; turn < 3; turn++) {
            std::vector<double> a(ORDER * ORDER), b(ORDER); for (int k = ORDER; k < n; k++) { if (k >= i && k - ORDER < j) continue; for (int p = 0; p < ORDER; p++) { b[p] += s[k] * s[k - 1 - p]; for (int q = 0; q <= p; q++) a[p * ORDER + q] += s[k - 1 - p] * s[k - 1 - q]; } }
            for (int p = 0; p < ORDER; p++) for (int q = 0; q < p; q++) a[q * ORDER + p] = a[p * ORDER + q]; const auto c = solve(a, b, ORDER, 1e-9); double e[ORDER + 1] = {1}; for (int p = 0; p < ORDER; p++) e[p + 1] = -c[p];
            std::vector<double> g(size_t(m) * m), r(m); for (int k = i; k < std::min(j + ORDER, n); k++) { double known = 0; for (int l = 0; l <= ORDER; l++) if (const int p = k - l; p >= 0 && (p < i || p >= j)) known += e[l] * s[p];
                for (int l = 0; l <= ORDER; l++) { const int p = k - l - i; if (p < 0 || p >= m) continue; r[p] -= e[l] * known; for (int o = 0; o <= ORDER; o++) if (const int q = k - o - i; q >= 0 && q < m) g[size_t(p) * m + q] += e[l] * e[o]; } }
            const auto y = solve(g, r, m, 1e-12); std::copy(y.begin(), y.end(), s.begin() + i); }
        std::vector<float> o(m); for (int k = 0; k < m; k++) o[k] = std::isfinite(s[i + k]) ? float(s[i + k]) : x[from + k]; return o; }
};
}
