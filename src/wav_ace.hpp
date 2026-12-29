// A WAV file's sound as 48,000 values per second for each of two channels, whatever it was: 16, 24 or 32 bits or floats, any rate, one channel or more (the first two count).
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace b4a::ace {
// Another rate through a windowed sinc of 24 zero crossings to each side, cut off at the lower of the two rates.
inline std::vector<float> to_rate(const std::vector<float>& s, int from, int to) {
    if (from == to || s.empty()) return s; const double low = std::min(1.0, double(to) / from) * 0.97, reach = 24 / low; const int64_t n = int64_t(s.size() / 2), m = int64_t(double(n) * to / from + 0.5); std::vector<float> o(size_t(m) * 2);
    constexpr int FINE = 512; std::vector<float> curve(24 * FINE + 2); for (size_t i = 0; i < curve.size(); i++) { const double x = double(i) / FINE, p = 3.14159265358979323846 * x; curve[i] = x >= 24 ? 0.0f : float((x < 1e-9 ? 1.0 : std::sin(p) / p) * (0.5 + 0.5 * std::cos(p / 24))); }
    for (int64_t t = 0; t < m; t++) { const double at = double(t) * from / to; double a = 0, b = 0, sum = 0; for (int64_t i = std::max<int64_t>(0, int64_t(std::ceil(at - reach))), e = std::min<int64_t>(n - 1, int64_t(at + reach)); i <= e; i++) { const double x = std::fabs(i - at) * low * FINE; const size_t k = size_t(x); if (k + 1 >= curve.size()) continue; const double g = curve[k] + (x - double(k)) * (curve[k + 1] - curve[k]); a += g * s[size_t(i) * 2]; b += g * s[size_t(i) * 2 + 1]; sum += g; }
        const double k = std::fabs(sum) > 0.1 ? 1 / sum : low; o[size_t(t) * 2] = float(a * k); o[size_t(t) * 2 + 1] = float(b * k); }
    return o;
}
inline std::vector<float> read_wav(const std::string& f, double most = 600) {
    auto u16 = [&](size_t i) { return uint32_t(uint8_t(f[i])) | uint32_t(uint8_t(f[i + 1])) << 8; }; auto u32 = [&](size_t i) { return u16(i) | u16(i + 2) << 16; }; if (f.size() < 44 || f.compare(0, 4, "RIFF") || f.compare(8, 4, "WAVE")) throw std::runtime_error("the recording must be a WAV file");
    uint32_t kind = 0, channels = 0, rate = 0, bits = 0; size_t data = 0, bytes = 0;
    for (size_t i = 12; i + 8 <= f.size();) { const size_t n = u32(i + 4); if (!f.compare(i, 4, "fmt ") && n >= 16 && i + 8 + n <= f.size()) { kind = u16(i + 8); channels = u16(i + 10); rate = u32(i + 12); bits = u16(i + 22); if (kind == 0xFFFE && n >= 40) kind = u16(i + 32); } else if (!f.compare(i, 4, "data")) { data = i + 8; bytes = std::min(n, f.size() - data); break; } i += 8 + n + (n & 1); }
    if (!data || !channels || channels > 64 || rate < 4000 || rate > 768000 || !((kind == 1 && (bits == 16 || bits == 24 || bits == 32)) || (kind == 3 && bits == 32))) throw std::runtime_error("this WAV file has a form that is not supported; 16, 24 or 32 bits are possible");
    const size_t w = bits / 8, frame = w * channels, n = bytes / frame; if (!n) throw std::runtime_error("the recording is empty"); if (double(n) / rate > most + 0.05) throw std::runtime_error("the recording is longer than " + std::to_string(int(most)) + " seconds");
    std::vector<float> s(n * 2); for (size_t t = 0; t < n; t++) for (size_t c = 0; c < 2; c++) { const size_t i = data + t * frame + std::min<size_t>(c, channels - 1) * w; float v; if (kind == 3) { const uint32_t u = u32(i); std::memcpy(&v, &u, 4); if (!std::isfinite(v)) v = 0; } else if (w == 2) v = float(int16_t(u16(i))) / 32768; else if (w == 3) v = float(int32_t(u16(i) << 8 | uint32_t(uint8_t(f[i + 2])) << 24) / 2147483648.0); else v = float(int32_t(u32(i)) / 2147483648.0); s[t * 2 + c] = std::clamp(v, -1.0f, 1.0f); }
    return to_rate(s, int(rate), 48000);
}
} // namespace b4a::ace
