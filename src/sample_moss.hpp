// The way from noise to a picture: the steps' times, the starting noise, and two samplers.
// Times: "simple" with a shift of 5, as in ComfyUI. Noise: the same numbers PyTorch's CPU generator gives for a seed, so a seed means the same picture as there.
// er_sde follows ER-SDE-Solver (Cui et al., arXiv 2309.06169), third order.
#pragma once
#include <cmath>
#include <functional>
#include <random>
#include <vector>

namespace b4a::moss {
class Noise {  // normal numbers 16 at a time from the Mersenne Twister, by Box and Muller
public:
    explicit Noise(uint64_t seed) : r_(uint32_t(seed)) {}
    void fill(std::vector<float>& v) { const size_t n = v.size(); for (auto& x : v) x = one(); for (size_t i = 0; i + 16 <= n; i += 16) turn(&v[i]); if (n % 16 && n >= 16) { float* e = &v[n - 16]; for (int i = 0; i < 16; i++) e[i] = one(); turn(e); } }
private:
    float one() { return float(r_() & ((1u << 24) - 1)) * (1.0f / float(1u << 24)); }
    static void turn(float* d) { for (int i = 0; i < 8; i++) { const float r = std::sqrt(-2.0f * std::log(1.0f - d[i])), a = 6.283185307179586f * d[i + 8]; d[i] = r * std::cos(a); d[i + 8] = r * std::sin(a); } }
    std::mt19937 r_;
};
inline double shifted(double t, double shift) { return shift * t / (1 + (shift - 1) * t); }
inline std::vector<float> simple_times(int steps, double shift = 5.0) { std::vector<float> s; for (int i = 0; i < steps; i++) s.push_back(float(shifted((1000 - int(i * (1000.0 / steps))) / 1000.0, shift))); s.push_back(0.0f); return s; }

// model(x, step) gives the picture the model expects at the end. done(step) may stop the run by returning false.
using Model = std::function<void(const std::vector<float>& x, size_t step, std::vector<float>& end)>; using Done = std::function<bool(size_t step)>;
inline bool euler(std::vector<float>& x, const std::vector<float>& s, const Model& model, const Done& done) {
    std::vector<float> e(x.size()); for (size_t i = 0; i + 1 < s.size(); i++) { model(x, i, e); const float f = s[i + 1] / s[i]; for (size_t k = 0; k < x.size(); k++) x[k] = e[k] + (x[k] - e[k]) * f; if (!done(i)) return false; } return true;
}
inline void er_sde_times(std::vector<float>& s, double shift = 5.0) { if (s.size() > 1 && s[0] >= 1) s[0] = float(shifted(1 - 1e-4, shift)); }  // at 1 the ratio of noise to picture has no value
inline bool er_sde(std::vector<float>& x, const std::vector<float>& s, uint64_t seed, const Model& model, const Done& done) {
    const size_t n = s.size() - 1; auto scale = [](double v) { return v * (std::exp(std::pow(v, 0.3)) + 10.0); }; std::vector<double> l; for (float v : s) l.push_back(double(v) / (1.0 - double(v))); Noise noise(seed); std::vector<float> e(x.size()), e1, d(x.size()), d1, z(x.size());
    for (size_t i = 0; i < n; i++) { model(x, i, e);
        if (s[i + 1] == 0) x = e;
        else { const double ls = l[i], lt = l[i + 1], as = s[i] / ls, at = s[i + 1] / lt, r = scale(lt) / scale(ls), dt = lt - ls, h = -dt / 200; double s1 = 0, s2 = 0; for (int k = 0; k < 200; k++) { const double p = lt + k * h, q = 1 / scale(p); s1 += q; s2 += (p - ls) * q; } s1 *= h; s2 *= h;
            const float a = float(at / as * r), b = float(at * (1 - r)); for (size_t k = 0; k < x.size(); k++) x[k] = a * x[k] + b * e[k];
            if (i >= 1) { const float g = float(1 / (ls - l[i - 1])), c = float(at * (dt + s1 * scale(lt))); for (size_t k = 0; k < x.size(); k++) { d[k] = (e[k] - e1[k]) * g; x[k] += c * d[k]; }
                if (i >= 2) { const float u = float(2 / (ls - l[i - 2])), w = float(at * (dt * dt / 2 + s2 * scale(lt))); for (size_t k = 0; k < x.size(); k++) x[k] += w * u * (d[k] - d1[k]); } d1 = d; }
            const double var = lt * lt - ls * ls * r * r; const float f = var > 0 ? float(at * std::sqrt(var)) : 0.0f; noise.fill(z); for (size_t k = 0; k < x.size(); k++) x[k] += f * z[k]; }
        e1 = e; if (!done(i)) return false; }
    return true;
}
} // namespace b4a::moss
