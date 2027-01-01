// Anima's text adapter: six small blocks that turn what Qwen3 makes of a prompt into the rows that the picture model was trained to look at. Its own rows start as T5's tokens.
// It runs once per prompt, on the processor. The forward pass follows kohya-ss/sd-scripts' anima_models.py and Hugging Face diffusers' condition_embedder_anima.py (both Apache-2.0);
// the code is our own.
#pragma once
#include <cmath>
#include "host_ace.hpp"

namespace b4a::anima {
using ace::checked; using moss::spread;
constexpr int TD = 1024, TH = 16, THD = 64, TF = 4096, TEXTS = 512;  // width, heads and their width, width of the wide layer, rows that the picture model expects at least

class Adapter {
    struct Look { std::vector<float> q, k, v, o, nq, nk; }; struct Block { Look self, cross; std::vector<float> n1, n2, n3, up, ub, down, db; };
public:
    explicit Adapter(const SafeTensors& f) {  // f.prefix stands before "llm_adapter"
        const std::string a = "llm_adapter."; words_ = f.floats(a + "embed.weight"); if (words_.size() % TD) throw std::runtime_error("the text adapter has an unexpected size");
        const auto look = [&](const std::string& p) { const size_t S = size_t(TD) * TD; return Look{checked(f, p + "q_proj.weight", S), checked(f, p + "k_proj.weight", S), checked(f, p + "v_proj.weight", S), checked(f, p + "o_proj.weight", S), checked(f, p + "q_norm.weight", THD), checked(f, p + "k_norm.weight", THD)}; };
        for (int i = 0; i < 6; i++) { const std::string p = a + "blocks." + std::to_string(i) + "."; blocks_.push_back({look(p + "self_attn."), look(p + "cross_attn."), checked(f, p + "norm_self_attn.weight", TD), checked(f, p + "norm_cross_attn.weight", TD), checked(f, p + "norm_mlp.weight", TD),
            checked(f, p + "mlp.0.weight", size_t(TF) * TD), checked(f, p + "mlp.0.bias", TF), checked(f, p + "mlp.2.weight", size_t(TF) * TD), checked(f, p + "mlp.2.bias", TD)}); }
        out_ = checked(f, a + "out_proj.weight", size_t(TD) * TD); ob_ = checked(f, a + "out_proj.bias", TD); last_ = checked(f, a + "norm.weight", TD);
    }
    // seen: Qwen3's rows, [m][1024]. Returns one row per token of T5's.
    std::vector<float> run(const std::vector<float>& seen, const std::vector<int>& ids) const {
        const size_t n = ids.size(), m = seen.size() / TD; if (!n || !m) throw std::runtime_error("the prompt has no tokens"); std::vector<float> x(n * TD); for (size_t t = 0; t < n; t++) { if (ids[t] < 0 || size_t(ids[t]) >= words_.size() / TD) throw std::runtime_error("a token beyond the vocabulary"); std::copy_n(&words_[size_t(ids[t]) * TD], TD, &x[t * TD]); }
        const auto add = [&](const std::vector<float>& y) { for (size_t i = 0; i < x.size(); i++) x[i] += y[i]; };
        for (auto& b : blocks_) { auto h = norm(x, b.n1); add(attend(b.self, h, h)); add(attend(b.cross, norm(x, b.n2), seen)); auto y = times(b.up, norm(x, b.n3), TD, TF, &b.ub); for (float& v : y) v = 0.5f * v * (1 + std::erf(v * 0.7071067811865476f)); add(times(b.down, y, TF, TD, &b.db)); }
        return norm(times(out_, x, TD, TD, &ob_), last_);
    }
private:
    static std::vector<float> norm(const std::vector<float>& x, const std::vector<float>& w) { std::vector<float> y(x.size()); for (size_t t = 0; t < x.size(); t += TD) { double s = 0; for (int k = 0; k < TD; k++) s += double(x[t + k]) * x[t + k]; const float r = float(1 / std::sqrt(s / TD + 1e-6)); for (int k = 0; k < TD; k++) y[t + k] = x[t + k] * r * w[k]; } return y; }
    // y[token][N] = w[N][K] x[token][K] + b. Each thread takes some rows of w for all tokens.
    static std::vector<float> times(const std::vector<float>& w, const std::vector<float>& x, size_t K, size_t N, const std::vector<float>* b = nullptr) {
        const size_t T = x.size() / K; std::vector<float> y(T * N); spread(N / 64, [&](size_t g) { for (size_t t = 0; t < T; t++) for (size_t r = g * 64; r < g * 64 + 64; r++) { const float *a = &w[r * K], *c = &x[t * K]; float s = 0; for (size_t k = 0; k < K; k++) s += a[k] * c[k]; y[t * N + r] = s + (b ? (*b)[r] : 0.0f); } }); return y; }
    static void turn(std::vector<float>& x, const std::vector<float>& w) {  // length 1 per channel, its factors, and the turn by the token's position
        const size_t T = x.size() / TD; for (size_t t = 0; t < T; t++) for (int h = 0; h < TH; h++) { float* v = &x[t * TD + h * THD]; double s = 0; for (int k = 0; k < THD; k++) s += double(v[k]) * v[k]; const float r = float(1 / std::sqrt(s / THD + 1e-6)); for (int k = 0; k < THD; k++) v[k] *= r * w[k];
            for (int k = 0; k < THD / 2; k++) { const double a = double(t) * std::pow(10000.0, -k / 32.0); const float c = float(std::cos(a)), i = float(std::sin(a)), p = v[k], q = v[k + THD / 2]; v[k] = p * c - q * i; v[k + THD / 2] = q * c + p * i; } } }
    static std::vector<float> attend(const Look& l, const std::vector<float>& x, const std::vector<float>& seen) {
        auto q = times(l.q, x, TD, TD), k = times(l.k, seen, TD, TD); const auto v = times(l.v, seen, TD, TD); turn(q, l.nq); turn(k, l.nk); const size_t n = q.size() / TD, m = k.size() / TD; std::vector<float> y(q.size(), 0.0f);
        spread(TH, [&](size_t h) { std::vector<float> s(m); for (size_t t = 0; t < n; t++) { float top = -1e30f; for (size_t j = 0; j < m; j++) { float d = 0; for (int c = 0; c < THD; c++) d += q[t * TD + h * THD + c] * k[j * TD + h * THD + c]; s[j] = d * 0.125f; top = std::max(top, s[j]); } float sum = 0; for (float& e : s) { e = std::exp(e - top); sum += e; }
            float* o = &y[t * TD + h * THD]; for (size_t j = 0; j < m; j++) { const float f = s[j] / sum; for (int c = 0; c < THD; c++) o[c] += f * v[j * TD + h * THD + c]; } } });
        return times(l.o, y, TD, TD);
    }
    std::vector<float> words_, out_, ob_, last_; std::vector<Block> blocks_;
};
} // namespace b4a::anima
