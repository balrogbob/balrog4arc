// Makes a picture larger and gives it the detail that belongs there, with SeedVR2-7B: enlarge it plainly, encode it, one step of the model, decode.
#pragma once
#include <chrono>
#include "engine_seedvr.hpp"
#include "sample_moss.hpp"
#include "vae_seedvr.hpp"

namespace b4a::moss {
// Enlarges or reduces [h][w][3] bytes to [H][W][3] floats, -1 .. 1, with Lanczos' filter over 3 pixels each way.
inline std::vector<float> resize(const uint8_t* rgb, int h, int w, int H, int W) {
    struct Taps { std::vector<int> first; std::vector<std::vector<float>> k; };
    const auto taps = [](int n, int N) { Taps t; const double s = double(n) / N, wide = std::max(1.0, s), pi = 3.14159265358979323846; for (int i = 0; i < N; i++) { const double c = (i + 0.5) * s; const int a = std::max(0, int(std::ceil(c - 3 * wide - 0.5))), b = std::min(n - 1, int(std::floor(c + 3 * wide - 0.5))); std::vector<float> k; double sum = 0; for (int j = a; j <= b; j++) { const double x = (j + 0.5 - c) / wide, f = std::fabs(x) < 1e-8 ? 1.0 : std::fabs(x) >= 3 ? 0.0 : 3 * std::sin(pi * x) * std::sin(pi * x / 3) / (pi * pi * x * x); k.push_back(float(f)); sum += f; } for (auto& f : k) f = float(f / sum); t.first.push_back(a); t.k.push_back(std::move(k)); } return t; };
    const Taps tx = taps(w, W), ty = taps(h, H); std::vector<float> mid(size_t(h) * W * 3), out(size_t(H) * W * 3);
    spread(h, [&](size_t y) { for (int x = 0; x < W; x++) for (int c = 0; c < 3; c++) { float s = 0; const auto& k = tx.k[x]; const uint8_t* p = rgb + (y * w + tx.first[x]) * 3 + c; for (size_t j = 0; j < k.size(); j++) s += k[j] * p[j * 3]; mid[(y * W + x) * 3 + c] = s; } });
    spread(H, [&](size_t y) { float* o = &out[y * W * 3]; std::fill_n(o, size_t(W) * 3, 0.0f); const auto& k = ty.k[y]; for (size_t j = 0; j < k.size(); j++) { const float* p = &mid[(size_t(ty.first[y]) + j) * W * 3]; for (int i = 0; i < W * 3; i++) o[i] += k[j] * p[i]; } for (int i = 0; i < W * 3; i++) o[i] = std::clamp(o[i], 0.0f, 255.0f) / 127.5f - 1.0f; });
    return out;
}
// The broad colours come from the enlarged picture, only the detail from the model: each tile shifts them a little, and each by another amount. Works on the mean difference of
// blocks of 16 x 16 pixels, smoothed over about 50 pixels each way. SeedVR's own colour fix, by wavelets, has the same aim. want: [h][PW][3], -1 .. 1.
inline void keep_colours(std::vector<uint8_t>& rgb, const std::vector<float>& want, int H, int W, int PW) {
    constexpr int B = 16, R = 9; const int h = (H + B - 1) / B, w = (W + B - 1) / B; std::vector<float> d(size_t(h) * w * 3), e(d.size()); float k[2 * R + 1]; for (int i = -R; i <= R; i++) k[i + R] = std::exp(-i * i / 18.0f);
    spread(h, [&](size_t y) { for (int x = 0; x < w; x++) { double s[3] = {0, 0, 0}; int n = 0; for (int j = int(y) * B; j < std::min(H, int(y) * B + B); j++) for (int i = x * B; i < std::min(W, x * B + B); i++, n++) for (int c = 0; c < 3; c++) s[c] += (want[(size_t(j) * PW + i) * 3 + c] + 1.0f) * 127.5f - rgb[(size_t(j) * W + i) * 3 + c]; for (int c = 0; c < 3; c++) d[(y * w + x) * 3 + c] = float(s[c] / n); } });
    const auto smooth = [&](const std::vector<float>& a, std::vector<float>& b, bool down) { spread(h, [&](size_t y) { for (int x = 0; x < w; x++) { float s[3] = {0, 0, 0}, n = 0; for (int i = -R; i <= R; i++) { const int v = int(y) + (down ? i : 0), u = x + (down ? 0 : i); if (v < 0 || v >= h || u < 0 || u >= w) continue; n += k[i + R]; for (int c = 0; c < 3; c++) s[c] += k[i + R] * a[(size_t(v) * w + u) * 3 + c]; } for (int c = 0; c < 3; c++) b[(y * w + x) * 3 + c] = s[c] / n; } }); }; smooth(d, e, false); smooth(e, d, true);
    spread(H, [&](size_t y) { const float fy = std::clamp((y + 0.5f) / B - 0.5f, 0.0f, h - 1.0f); const int y0 = int(fy), y1 = std::min(y0 + 1, h - 1); for (int x = 0; x < W; x++) { const float fx = std::clamp((x + 0.5f) / B - 0.5f, 0.0f, w - 1.0f); const int x0 = int(fx), x1 = std::min(x0 + 1, w - 1); const float a = fy - y0, b = fx - x0;
        for (int c = 0; c < 3; c++) { const auto at = [&](int v, int u) { return d[(size_t(v) * w + u) * 3 + c]; }; uint8_t& o = rgb[(y * W + x) * 3 + c]; o = uint8_t(std::lround(std::clamp(o + (at(y0, x0) * (1 - b) + at(y0, x1) * b) * (1 - a) + (at(y1, x0) * (1 - b) + at(y1, x1) * b) * a, 0.0f, 255.0f))); } } });
}
struct UpscaleTimes { double load = 0, encode = 0, step = 0, decode = 0; };
class Upscaler {
public:
    Upscaler(sycl::queue q, std::string model, std::string vae) : q_(std::move(q)), model_(std::move(model)), vae_(std::move(vae)), encoder_(q_, vae_), decoder_(q_, vae_), engine_(q_, model_) {}
    size_t vram() const { return encoder_.vram() + decoder_.vram() + engine_.vram(); }
    bool is(const std::string& model, const std::string& vae) const { return model == model_ && vae == vae_; }
    static bool fits(int H, int W) { return size_t((H + 63) / 64) * ((W + 63) / 64) * 16 <= SeedEngine::MOST; }
    // rgb: [h][w][3]. Returns [H][W][3]; empty if step(how much of the whole, 0 .. 1) says no.
    std::vector<uint8_t> run(const uint8_t* rgb, int h, int w, int H, int W, uint64_t seed, const std::function<bool(float)>& step = {}, UpscaleTimes* times = nullptr) {
        if (h < 16 || w < 16 || H < 64 || W < 64 || !fits(H, W)) throw std::runtime_error("the upscaler cannot make a picture of this size");
        const int PH = (H + 63) / 64 * 64, PW = (W + 63) / 64 * 64, lh = PH / 8, lw = PW / 8; auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; UpscaleTimes t; double at = now(); const auto lap = [&](double& to) { const double n = now(); to += n - at; at = n; };
        std::vector<float> big; { const auto r = resize(rgb, h, w, H, W); big.resize(size_t(PH) * PW * 3); for (int y = 0; y < PH; y++) for (int x = 0; x < PW; x++) { const int sy = y < H ? y : std::max(0, 2 * H - 1 - y), sx = x < W ? x : std::max(0, 2 * W - 1 - x); for (int c = 0; c < 3; c++) big[(size_t(y) * PW + x) * 3 + c] = r[(size_t(sy) * W + sx) * 3 + c]; } }  // mirrored up to a multiple of 64
        const auto part = [&](float from, float share) { return [&step, from, share](int i, int n) { return !step || step(from + share * i / n); }; };
        const auto low = encoder_.encode(big.data(), lh, lw, part(0.0f, 0.2f)); if (low.empty()) return {}; lap(t.encode);
        std::vector<float> noise(low.size()); Noise(seed).fill(noise); const auto end = engine_.run(low.data(), noise.data(), lh, lw, part(0.2f, 0.5f)); if (end.empty()) return {}; lap(t.step);
        std::vector<uint8_t> out(size_t(H) * W * 3); int lines = 0; decoder_.decode(end.data(), lh, lw, [&](int y, const float* r) { lines++; if (y < H) for (int i = 0; i < W * 3; i++) out[size_t(y) * W * 3 + i] = uint8_t(std::lround(std::clamp((r[i] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f))); }, part(0.7f, 0.3f)); if (lines < PH) return {}; keep_colours(out, big, H, W, PW); lap(t.decode); if (times) *times = t; return out;
    }
private:
    sycl::queue q_; std::string model_, vae_; SeedEncoder encoder_; SeedDecoder decoder_; SeedEngine engine_;
};
} // namespace b4a::moss
