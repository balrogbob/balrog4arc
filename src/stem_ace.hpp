// Did ACE-Step do what "extract", "add" and "complete" ask for? With some seeds it only copies the recording, with others it makes up music that is not in it.
// Compares the two sounds in 32 bands of pitch, 25 times a second. Works on the processor.
#pragma once
#include <algorithm>
#include <cmath>
#include <complex>
#include <vector>

namespace b4a::ace {
class Likeness {
public:
    struct Score { double copy = 0, found = 1; };  // copy: how much of the recording the result explains, 1: it is the recording. found: how much of the result is in the recording
    explicit Likeness(const std::vector<float>& recording) : x_(bands(recording)) {
        std::vector<double> sum(BANDS, 1e-9); for (size_t i = 0; i < x_.size(); i++) sum[i % BANDS] += x_[i] * x_[i]; weight_.resize(BANDS); const double frames = std::max<double>(1, double(x_.size() / BANDS));
        for (int b = 0; b < BANDS; b++) weight_[b] = 1 / std::sqrt(sum[b] / frames);  // each band counts alike
        for (size_t i = 0; i < x_.size(); i++) x_[i] *= weight_[i % BANDS]; }
    Score of(const std::vector<float>& sound) const {
        auto s = bands(sound); const size_t n = std::min(s.size(), x_.size()); double xs = 0, ss = 1e-9, xx = 1e-9, over = 0, apart = 0;
        for (size_t i = 0; i < n; i++) { s[i] *= weight_[i % BANDS]; xs += s[i] * x_[i]; ss += s[i] * s[i]; xx += x_[i] * x_[i]; } const double level = xs / ss;
        for (size_t i = 0; i < n; i++) { const double a = s[i] * level, d = a - x_[i]; apart += d * d; if (d > 0) over += d * d; }
        return {1 - apart / xx, 1 - over / (ss * level * level + 1e-9)}; }
private:
    static constexpr int BANDS = 32, N = 2048, HOP = 1920;
    std::vector<double> x_, weight_;
    // [frames][32]: the strength of each band
    static std::vector<double> bands(const std::vector<float>& sound) {
        const size_t n = sound.size() / 2, frames = n > N ? (n - N) / HOP : 0; std::vector<double> out(frames * BANDS), hann(N); for (int i = 0; i < N; i++) hann[i] = 0.5 - 0.5 * std::cos(6.283185307179586 * i / (N - 1));
        std::vector<std::complex<float>> turn(N / 2), a(N); for (int i = 0; i < N / 2; i++) turn[i] = std::polar(1.0f, float(-6.283185307179586 * i / N)); int edge[BANDS + 1]; for (int b = 0; b <= BANDS; b++) edge[b] = int(std::ceil(60 * std::pow(200.0, double(b) / BANDS) * N / 48000));
        for (size_t f = 0; f < frames; f++) {
            for (int i = 0, j = 0; i < N; i++) { const size_t at = (f * HOP + size_t(i)) * 2; a[size_t(j)] = float((sound[at] + sound[at + 1]) * 0.5 * hann[i]); int bit = N >> 1; for (; j & bit; bit >>= 1) j ^= bit; j |= bit; }
            for (int len = 2; len <= N; len <<= 1) for (int i = 0; i < N; i += len) for (int k = 0; k < len / 2; k++) { const auto v = a[size_t(i + k + len / 2)] * turn[size_t(k * (N / len))], u = a[size_t(i + k)]; a[size_t(i + k)] = u + v; a[size_t(i + k + len / 2)] = u - v; }
            for (int b = 0; b < BANDS; b++) { double e = 0; for (int i = edge[b]; i < std::max(edge[b + 1], edge[b] + 1); i++) e += std::norm(a[size_t(i)]); out[f * BANDS + b] = std::sqrt(e); } }
        return out; }
};
} // namespace b4a::ace
