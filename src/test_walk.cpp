// The steps from noise to music (sampler_ace.hpp) with a made-up model, for tests/walk_reference.py, which walks the same way with ACE-Step's formulas.
// Usage: test_walk OUT.bin WAY GUIDANCE ANGLE FROM TO CORRECT CLAMP SMOOTH SKETCH KEEP STEPS
#include <cstdio>
#include <cstdlib>
#include <string>
#include "sampler_ace.hpp"
using namespace b4a::ace;
int main(int c, char** a) {
    if (c != 13) return 2; const int rows = 41, n = std::atoi(a[12]); Walk w; const std::string way = a[2]; w.way = way == "heun" ? Walk::Way::Heun : way == "sde" ? Walk::Way::Chance : Walk::Way::Euler;
    w.guidance = std::atof(a[3]); w.by_angle = a[4][0] == '1'; w.from = std::atof(a[5]); w.to = std::atof(a[6]); w.correct = a[7][0] == '1'; w.clamp = std::atof(a[8]); w.smooth = std::atof(a[9]); w.sketch = std::atof(a[10]); for (int i = 0; i < n; i++) { const double u = 1 - double(i) / n; w.at.push_back(float(3 * u / (1 + 2 * u))); }
    auto made = [&](double f) { Rows v(size_t(rows) * CH); for (size_t k = 0; k < v.size(); k++) v[k] = float(1.4 * std::sin(f * double(k) + 0.3 * f)); return v; };
    Rows x = made(12.9898); int drawn = 0; Keep keep; keep.clean = made(7.77); keep.keep.assign(rows, 1); for (int i = 12; i < 25; i++) keep.keep[i] = 0;
    const bool ok = walk(w, x, [&](const Rows& x, size_t i, bool sketch, bool plain, Rows& v) { const double t = w.at[i], g = plain ? 0.6 : 1.0, s = sketch ? 0.2 : 0.5; v.resize(x.size()); for (size_t k = 0; k < x.size(); k++) v[k] = float(g * std::sin(2.0 * x[k] + t + 0.05 * double(k % CH)) + s * x[k]); },
        [&](Rows& v) { v = made(5.1 + ++drawn); }, [](int, int) { return true; }, a[11][0] == '1' ? &keep : nullptr);
    FILE* f = fopen(a[1], "wb"); if (!ok || !f) return 1; fwrite(x.data(), 4, x.size(), f); fclose(f); return 0;
}
