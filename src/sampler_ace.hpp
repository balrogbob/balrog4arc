// The way from noise to music, step by step, for ACE-Step 1.5: which way to go at each step, how the full model is guided, and what is kept of another recording.
// Written after ACE-Step's own code (MIT; acestep/models/base, common/apg_guidance.py, core/generation/handler/repaint_step_injection.py). All of it is small work on the processor.
#pragma once
#include <functional>
#include "host_ace.hpp"

namespace b4a::ace {
using Rows = std::vector<float>;  // [rows][64]

// What stays as it was: `keep` is 0 for the rows that are made anew, 1 for the others. For the first `share` of the steps they are put back after each step, with as much
// noise as belongs there; at the end the two run into each other over `soft` rows.
struct Keep { Rows clean; std::vector<char> keep; double share = 0.5; int soft = 10; };

struct Walk {
    enum class Way { Euler, Heun, Chance } way = Way::Euler;  // Heun: looks ahead at each step, twice the work. Chance: throws away the noise after each step and takes new one ("sde")
    std::vector<float> at;                    // how much noise is left before each step, from 1 down
    double sketch = 1;                        // for this share of the steps the sketch counts
    double guidance = 1, from = 0, to = 1;    // the full model's guidance, and between which amounts of noise
    bool by_angle = false;                    // ADG instead of APG
    bool correct = false;                     // DCW
    double clamp = 0, smooth = 0;             // no step longer than this share of what there is; this share of the last step in the next
};

// DCW after a step (arXiv 2604.16044, with ACE-Step's strengths): what two neighbouring rows have in common, and what sets them apart, is pushed a little further from the
// finished song that this step expects, x - v t. It makes up for the gap between the noise a few-step sampler leaves and the noise the model was trained on. The common part
// counts most at the start, the difference at the end. A last row without a neighbour is taken with one of zeros.
inline void push_apart(Rows& to, const Rows& x, const Rows& v, float t) {
    const float low = 0.05f * t, high = 0.02f * (1 - t); const size_t rows = to.size() / CH; auto gap = [&](size_t k) { return to[k] - (x[k] - v[k] * t); };
    for (size_t i = 0; i < rows; i += 2) for (size_t c = 0; c < CH; c++) {
        const size_t a = i * CH + c, b = a + CH; const bool pair = i + 1 < rows; const float ga = gap(a), gb = pair ? gap(b) : 0.0f, both = low * (ga + gb) / 2, apart = high * (ga - gb) / 2;
        to[a] = to[a] + both + apart; if (pair) to[b] = to[b] + both - apart; }
}
// ADG: turns the expected song away from the one without a description, by an angle, row by row. with, without: the two steps; the first becomes the guided one.
inline void guide_by_angle(Rows& with, const Rows& without, const Rows& x, double t, double strength) {
    const double most = 3.14 / 6, weight = std::max(strength - 1, 0.0) + 1e-3; double a[CH], b[CH];
    for (size_t row = 0; row < with.size(); row += CH) {
        double aa = 0, bb = 0, ab = 0; for (int c = 0; c < CH; c++) { a[c] = x[row + c] - t * with[row + c]; b[c] = x[row + c] - t * without[row + c]; aa += a[c] * a[c]; bb += b[c] * b[c]; ab += a[c] * b[c]; }
        const double angle = std::acos(std::clamp(ab / std::max(std::sqrt(aa * bb), 1e-24), -1.0, 1.0)), turn = std::clamp(weight * angle, -most, most), s = std::sin(angle), k = s > 1e-3 ? std::sin(turn) / s : weight, along = (ab - bb) / (bb + 1e-8);
        for (int c = 0; c < CH; c++) with[row + c] = float((x[row + c] - (std::cos(turn) * a[c] + k * (a[c] - b[c] - along * b[c]))) / t); }
}
inline double length_of(const Rows& v) { double s = 0; for (float a : v) s += double(a) * a; return std::sqrt(s); }

// model(x, i, sketch, plain, v): the way to go from x at step i; with the sketch or without; plain: without the description. noise(v): fills v with new noise.
// x: the noise to begin with; it is replaced by the music. Gives false if `go` wanted to stop.
using Model = std::function<void(const Rows& x, size_t i, bool sketch, bool plain, Rows& v)>;
inline bool walk(const Walk& w, Rows& x, const Model& model, const std::function<void(Rows&)>& noise, const std::function<bool(int, int)>& go, const Keep* keep = nullptr) {
    const int n = int(w.at.size()), sketched = int(n * w.sketch), put_back = keep ? int(std::nearbyint(keep->share * n)) : 0; const Rows first = keep ? x : Rows(); Guide guide; Rows v, last, plain, next, ahead;
    auto shorten = [&](Rows& a, const Rows& from) { if (w.clamp <= 0) return; const double k = std::min(1.0, w.clamp * length_of(from) / (length_of(a) + 1e-10)); if (k < 1) for (float& f : a) f = float(f * k); };
    auto mix = [&](Rows& a, const Rows& with) { if (w.smooth > 0 && with.size() == a.size()) for (size_t k = 0; k < a.size(); k++) a[k] = float((1 - w.smooth) * a[k] + w.smooth * with[k]); };
    for (int i = 0; i < n; i++) {
        if (!go(i, n)) return false; const float t = w.at[i], then = i + 1 < n ? w.at[i + 1] : 0.0f, d = t - then; const bool sketch = i < sketched, end = i + 1 == n; auto guided = [&](float t) { return w.guidance > 1 && t >= w.from && t <= w.to; };
        model(x, size_t(i), sketch, false, v);
        if (guided(t)) { model(x, size_t(i), sketch, true, plain); if (w.by_angle) guide_by_angle(v, plain, x, t, w.guidance); else guide.apply(v, plain, w.guidance); }
        shorten(v, x); mix(v, last); next.resize(x.size());
        if (w.way == Walk::Way::Chance && !end) { noise(next); for (size_t k = 0; k < x.size(); k++) next[k] = then * next[k] + (1 - then) * (x[k] - v[k] * t); last = v; }
        else {
            for (size_t k = 0; k < x.size(); k++) next[k] = x[k] - v[k] * d;
            last = v;
            if (w.way == Walk::Way::Heun && !end) {
                model(next, size_t(i) + 1, sketch, false, ahead);
                if (guided(then)) { model(next, size_t(i) + 1, sketch, true, plain); if (w.by_angle) guide_by_angle(ahead, plain, next, then, w.guidance); else for (size_t k = 0; k < x.size(); k++) ahead[k] = float(plain[k] + w.guidance * (ahead[k] - plain[k])); }
                shorten(ahead, next); mix(ahead, v); for (size_t k = 0; k < x.size(); k++) { last[k] = 0.5f * (v[k] + ahead[k]); next[k] = x[k] - last[k] * d; } } }
        if (w.correct && !end) push_apart(next, x, v, t);
        x.swap(next);
        if (i < put_back) for (size_t r = 0; r < keep->keep.size(); r++) if (keep->keep[r]) for (size_t k = r * CH; k < (r + 1) * CH; k++) x[k] = then * first[k] + (1 - then) * keep->clean[k];
    }
    if (keep && keep->soft > 0) {
        const auto& K = keep->keep; const int rows = int(K.size()); int left = 0, right = rows; while (left < rows && K[left]) left++; while (right > left && K[right - 1]) right--;
        if (left < right) { const int a = std::max(left - keep->soft, 0), b = std::min(right + keep->soft, rows); for (int r = 0; r < rows; r++) { if (r >= left && r < right) continue;
            const float m = r < left ? r < a ? 0.0f : float(r - a + 1) / (left - a + 1) : r >= b ? 0.0f : float(b - r) / (b - right + 1); for (size_t k = size_t(r) * CH; k < size_t(r + 1) * CH; k++) x[k] = m * x[k] + (1 - m) * keep->clean[k]; } } }
    return true;
}

// Rewords a recording (flow edit; acestep/models/common/flow_edit.py): at each step from `from` to `to` (shares of the steps) the recording gets fresh noise, and the difference between the ways that the new
// and the old words would go is added to it. Later steps, if any, follow the new words alone. x: the recording, replaced by the result. model(x, i, old, plain, v): old: with the old words.
inline bool reword(const Walk& w, Rows& x, double from, double to, int draws, const Model& model, const std::function<void(Rows&)>& noise, const std::function<bool(int, int)>& go) {
    const int n = int(w.at.size()), first = int(n * from), last = int(n * to); const Rows source = x; Guide g[2]; Rows past[2], fresh(x.size()), at[2], plain, v, alone; for (auto& a : at) a.resize(x.size());
    auto shorten = [&](Rows& a, const Rows& of) { if (w.clamp <= 0) return; const double k = std::min(1.0, w.clamp * length_of(of) / (length_of(a) + 1e-10)); if (k < 1) for (float& f : a) f = float(f * k); };
    auto mix = [&](Rows& a, Rows& before) { if (w.smooth > 0 && before.size() == a.size()) for (size_t k = 0; k < a.size(); k++) a[k] = float((1 - w.smooth) * a[k] + w.smooth * before[k]); before = a; };
    for (int i = first; i < n; i++) {
        if (!go(i, n)) return false; const float t = w.at[i], d = t - (i + 1 < n ? w.at[i + 1] : 0.0f); const bool guided = w.guidance > 1 && t >= w.from && t <= w.to;
        auto start = [&] { noise(fresh); const Rows& so = alone.empty() ? x : alone; for (size_t k = 0; k < x.size(); k++) { at[1][k] = (1 - t) * source[k] + t * fresh[k]; at[0][k] = so[k] + at[1][k] - source[k]; } };
        if (i < last) {
            Rows sum[2], with[2], without[2]; const Guide before[2] = {g[0], g[1]};
            for (int j = 0; j < draws; j++) { start(); for (int old = 0; old < 2; old++) { model(at[old], size_t(i), old, false, v); if (guided) { model(at[old], size_t(i), old, true, plain); auto add = [&](Rows& to, const Rows& a) { if (to.empty()) to.assign(a.size(), 0.0f); for (size_t k = 0; k < a.size(); k++) to[k] += a[k] / draws; }; if (draws > 1) { add(with[old], v); add(without[old], plain); } g[old] = before[old]; g[old].apply(v, plain, w.guidance); }
                    shorten(v, at[old]); if (sum[old].empty()) sum[old].assign(v.size(), 0.0f); for (size_t k = 0; k < v.size(); k++) sum[old][k] += v[k] / draws; } }
            if (guided && draws > 1) for (int old = 0; old < 2; old++) { g[old] = before[old]; g[old].apply(with[old], without[old], w.guidance); }  // the guidance goes on from the mean of the draws
            for (int old = 0; old < 2; old++) mix(sum[old], past[old]); for (size_t k = 0; k < x.size(); k++) x[k] -= d * (sum[0][k] - sum[1][k]);
        } else {
            if (alone.empty()) { start(); alone = at[0]; } model(alone, size_t(i), false, false, v); if (guided) { model(alone, size_t(i), false, true, plain); g[0].apply(v, plain, w.guidance); } shorten(v, alone); mix(v, past[0]); for (size_t k = 0; k < x.size(); k++) alone[k] -= d * v[k]; }
    }
    if (!alone.empty()) x = alone; return true;
}
} // namespace b4a::ace
