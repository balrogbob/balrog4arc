// What ACE-Step's engines on the card and on the processor have in common: sizes, positions, words, the planner's codes, and what a moment of the way from noise to music
// means for the layers. The forward pass follows ACE-Step's modeling_acestep_v15_turbo.py (MIT). The code is our own.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
#include "moss_weights.hpp"

namespace b4a::ace {
using moss::spread;
constexpr int CH = 64, WIDE = 2048, DEEP = 6144, LAYERS = 24, FIRST_CODE = 151669, CODES = 64000;  // the planner's vocabulary: words and signs, then the codes
inline std::vector<float> checked(const SafeTensors& f, const std::string& n, size_t size) { auto v = f.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
// The positions' angles, [token][cos of 64, sin of 64]. wrap: the count starts again after so many tokens.
inline std::vector<float> rope(int T, int wrap = 1 << 30, int first = 0) {
    std::vector<float> r(size_t(T) * 128); double f[64]; for (int i = 0; i < 64; i++) f[i] = std::pow(1e6, -i / 64.0);
    for (int t = 0; t < T; t++) for (int i = 0; i < 64; i++) { const double a = (first + t) % wrap * f[i]; r[size_t(t) * 128 + i] = float(std::cos(a)); r[size_t(t) * 128 + 64 + i] = float(std::sin(a)); } return r;
}

// A language model's table of words, read from the file as it is needed.
class Table {
public:
    Table(SafeTensors& f, const std::string& path, int width, int layers) : f_(f), width_(width) {
        f.prefix = f.find("embed_tokens.weight") ? "" : "model."; t_ = f.find("embed_tokens.weight"); const std::string l = "layers."; if (!t_ || t_->type != "BF16" || t_->dims.size() != 2 || t_->dims[1] != uint64_t(width) || !f.find(l + std::to_string(layers - 1) + ".mlp.up_proj.weight") || f.find(l + std::to_string(layers) + ".mlp.up_proj.weight")) throw std::runtime_error(path + " is not the language model that is expected here"); }
    int count() const { return int(t_->dims[0]); }
    void row(int id, float* to) const { if (id < 0 || id >= count()) throw std::runtime_error("a token beyond the vocabulary"); std::vector<uint16_t> h(size_t(width_), 0); f_.read(*t_, h.data(), uint64_t(id) * width_ * 2, uint64_t(width_) * 2); for (int k = 0; k < width_; k++) { const uint32_t u = uint32_t(h[k]) << 16; std::memcpy(to + k, &u, 4); } }
    std::vector<float> rows(const std::vector<int>& ids) const { std::vector<float> o(ids.size() * width_); for (size_t i = 0; i < ids.size(); i++) row(ids[i], &o[i * width_]); return o; }
private:
    const SafeTensors& f_; const std::remove_reference_t<decltype(*std::declval<SafeTensors>().find(""))>* t_ = nullptr; int width_;
};
// One code as the quantizer's six numbers (8, 8, 8, 5, 5 and 5 levels from -1 to 1) and through its matrix.
struct Codebook {
    std::vector<float> w, b; explicit Codebook(const SafeTensors& f) : w(checked(f, "tokenizer.quantizer.project_out.weight", size_t(WIDE) * 6)), b(checked(f, "tokenizer.quantizer.project_out.bias", WIDE)) {}
    void spell(int code, float* to) const { if (code < 0 || code >= CODES) throw std::runtime_error("a code beyond 64000"); constexpr int L[6] = {8, 8, 8, 5, 5, 5}; float v[6]; for (int i = 0; i < 6; i++) { v[i] = float(code % L[i]) * 2 / float(L[i] - 1) - 1; code /= L[i]; } for (int k = 0; k < WIDE; k++) { float s = b[k]; for (int i = 0; i < 6; i++) s += w[size_t(k) * 6 + i] * v[i]; to[k] = s; } }
};
// The other way round: six numbers from a row of 2048, each rounded to one of its levels, and those as one code. The rule is lucidrains' ResidualFSQ (MIT) as ACE-Step sets it up.
struct Rounder {
    std::vector<float> w, b; explicit Rounder(const SafeTensors& f) : w(checked(f, "tokenizer.quantizer.project_in.weight", size_t(WIDE) * 6)), b(checked(f, "tokenizer.quantizer.project_in.bias", 6)) {}
    int code(const float* row) const { constexpr int L[6] = {8, 8, 8, 5, 5, 5}; int c = 0, base = 1; for (int i = 0; i < 6; i++) { double s = b[i]; for (int k = 0; k < WIDE; k++) s += double(w[size_t(i) * WIDE + k]) * row[k]; const double edge = 1 + 1.0 / (L[i] - 1); s = std::clamp(std::tanh(s / edge) * edge, -1.0, 1.0); c += int(std::floor((L[i] - 1) * (s + 1) / 2 + 0.5)) * base; base *= L[i]; } return c; }
};
// The way in is a matrix over two rows at once, [2048][384]; the way out one that makes two, [128][2048].
inline std::vector<float> way_in(const SafeTensors& f) { auto w = checked(f, "decoder.proj_in.1.weight", size_t(WIDE) * 384); std::vector<float> m(w.size()); for (size_t n = 0; n < WIDE; n++) for (size_t c = 0; c < 192; c++) for (size_t j = 0; j < 2; j++) m[n * 384 + j * 192 + c] = w[(n * 192 + c) * 2 + j]; return m; }
inline std::vector<float> way_out(const SafeTensors& f, std::vector<float>& bias) { auto w = checked(f, "decoder.proj_out.1.weight", size_t(WIDE) * 128); bias = checked(f, "decoder.proj_out.1.bias", CH); std::vector<float> m(w.size()); for (size_t k = 0; k < WIDE; k++) for (size_t c = 0; c < CH; c++) for (size_t j = 0; j < 2; j++) m[(j * CH + c) * WIDE + k] = w[(k * CH + c) * 2 + j]; bias.insert(bias.end(), bias.begin(), bias.begin() + CH); return m; }

// The shifts, scales and gates of all layers for the times (0 .. 1).
class Clock {
    struct Layer { std::vector<float> n1, n2, table; }; std::vector<Layer> layers_; std::vector<float> out_norm_, out_table_;
public:
    static constexpr size_t STEP = size_t(LAYERS) * 6 * WIDE + 2 * WIDE;
    Clock(const SafeTensors& f, const std::string& path) {
        if (!f.find("decoder.layers.23.mlp.up_proj.weight") || f.find("decoder.layers.24.mlp.up_proj.weight") || f.at("decoder.proj_in.1.weight").dims != std::vector<uint64_t>{WIDE, 192, 2}) throw std::runtime_error(path + " is not an ACE-Step 1.5 music model");
        for (int i = 0; i < LAYERS; i++) { const std::string p = "decoder.layers." + std::to_string(i) + "."; layers_.push_back({checked(f, p + "self_attn_norm.weight", WIDE), checked(f, p + "mlp_norm.weight", WIDE), checked(f, p + "scale_shift_table", 6 * WIDE)}); }
        out_norm_ = checked(f, "decoder.norm_out.weight", WIDE); out_table_ = checked(f, "decoder.scale_shift_table", 2 * WIDE); }
    // [step][layer][6 rows], then the two of the way out. back: a factor for the feed-forward's gate.
    std::vector<float> turns(const SafeTensors& f, const std::vector<float>& t, float back) const {
        const auto a = embed(f, "decoder.time_embed", t), b = embed(f, "decoder.time_embed_r", std::vector<float>(t.size(), 0.0f)); std::vector<float> o(t.size() * STEP);
        spread(t.size(), [&](size_t s) { float* p = &o[s * STEP]; const float *e = &a[s * 7 * WIDE], *r = &b[s * 7 * WIDE];
            for (auto& l : layers_) { auto m = [&](int i, int k) { return l.table[i * WIDE + k] + e[(i + 1) * WIDE + k] + r[(i + 1) * WIDE + k]; }; for (int k = 0; k < WIDE; k++) { p[k] = l.n1[k] * (1 + m(1, k)); p[WIDE + k] = m(0, k); p[2 * WIDE + k] = m(2, k); p[3 * WIDE + k] = l.n2[k] * (1 + m(4, k)); p[4 * WIDE + k] = m(3, k); p[5 * WIDE + k] = m(5, k) * back; } p += 6 * WIDE; }
            for (int k = 0; k < WIDE; k++) { const float v = e[k] + r[k]; p[k] = out_norm_[k] * (1 + out_table_[WIDE + k] + v); p[WIDE + k] = out_table_[k] + v; } }); return o; }
private:
    // [time][7 rows]: the time's own row, then the six for the layers.
    static std::vector<float> embed(const SafeTensors& f_, const std::string& p, const std::vector<float>& t) {
        const auto w1 = checked(f_, p + ".linear_1.weight", size_t(WIDE) * 256), b1 = checked(f_, p + ".linear_1.bias", WIDE), w2 = checked(f_, p + ".linear_2.weight", size_t(WIDE) * WIDE), b2 = checked(f_, p + ".linear_2.bias", WIDE), w3 = checked(f_, p + ".time_proj.weight", size_t(6 * WIDE) * WIDE), b3 = checked(f_, p + ".time_proj.bias", 6 * WIDE); std::vector<float> o(t.size() * 7 * WIDE);
        auto mul = [](const std::vector<float>& w, const std::vector<float>& b, const float* x, size_t N, size_t K, float* y) { for (size_t n = 0; n < N; n++) {
#pragma clang fp reassociate(on) contract(fast)
                float s = 0; const float* r = &w[n * K]; for (size_t k = 0; k < K; k++) s += r[k] * x[k]; y[n] = s + b[n]; } }; auto swish = [](float v) { return v / (1 + std::exp(-v)); };
        spread(t.size(), [&](size_t i) { std::vector<float> f(256), y(WIDE); float* e = &o[i * 7 * WIDE]; for (int j = 0; j < 128; j++) { const double a = double(t[i]) * 1000.0 * std::pow(10000.0, -j / 128.0); f[j] = float(std::cos(a)); f[128 + j] = float(std::sin(a)); } mul(w1, b1, f.data(), WIDE, 256, y.data()); for (auto& v : y) v = swish(v); mul(w2, b2, y.data(), WIDE, WIDE, e); for (int k = 0; k < WIDE; k++) y[k] = swish(e[k]); mul(w3, b3, y.data(), 6 * WIDE, WIDE, e + WIDE); });
        return o;
    }
};

// The full model's guidance: every step is computed with the condition and without it, and what sets the two apart is made stronger. As in ACE-Step's apg_guidance.py (MIT; "adaptive
// projected guidance"): the difference carries on from step to step, may not grow past 2.5 for a channel, and only its part at right angles to the step itself counts.
class Guide {
    std::vector<double> past_;
public:
    // with, without: [rows][64]. The guided step takes the place of `with`.
    void apply(std::vector<float>& with, const std::vector<float>& without, double strength) {
        past_.resize(with.size(), 0.0);
        for (size_t c = 0; c < CH; c++) { double size = 0, own = 0, along = 0;
            for (size_t i = c; i < with.size(); i += CH) { double& p = past_[i]; p = double(with[i]) - without[i] - 0.75 * p; size += p * p; own += double(with[i]) * with[i]; along += p * with[i]; }
            const double less = std::min(1.0, 2.5 / std::max(std::sqrt(size), 1e-12)); along /= std::max(own, 1e-24); for (size_t i = c; i < with.size(); i += CH) with[i] = float(with[i] + (strength - 1) * less * (past_[i] - along * with[i])); } }
};
} // namespace b4a::ace
