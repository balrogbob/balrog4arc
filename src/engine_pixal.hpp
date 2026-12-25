// Pixal3D's four transformers from their int8 .safetensors file, one at a time: where something is, its rough shape, its fine shape, its colours. Each has 30 blocks of
// width 1536 over the tokens of a 3D grid: attention among all of them, attention to a summary of the pictures, and the pictures' rows projected onto each token.
// The networks follow TencentARC/Pixal3D (MIT). The file is rotated like MOSS-Image's, so the matrices run in kernels_moss.hpp.
#pragma once
#include <deque>
#include <functional>
#include <future>
#include "engine_moss.hpp"
#include "kernels_pixal.hpp"

namespace b4a::pixal {
struct Spot { int x, y, z; };  // a place in the grid

class Flow {
    static constexpr int LAYERS = 30, ROOM = 8192;
    struct Int8 { int8_t* w; float* s; };
    // fixed: [qkv's bias 3][q's, k's, cross q's factors][cross q's bias][norm2's scale and shift][ones][the bias of the pictures' attention, then the same with the projection's][W3]
    struct Layer { Int8 qkv, o, q, co, proj, up, down; float *fixed, *up_bias, *kv, *turn; std::vector<float> mod, o_bias, down_bias; bool bound; };
public:
    // which: structure_model, img2shape_512, img2shape or shape2txt. summary: [5][1024], from the pictures.
    Flow(sycl::queue q, const std::string& path, const std::string& which, const std::vector<float>& summary) : q_(std::move(q)), mem_(q_), f_(path) {
        f_.prefix = "model." + which + "."; if (!f_.find("blocks.29.cross_attn.proj_linear.weight_scale") || f_.find("blocks.30.modulation") || summary.size() != SUMMARY * 1024) throw std::runtime_error(path + " is not a Pixal3D model with int8 matrices");
        in_n = int(f_.at("input_layer.weight").dims.at(1)); out_n = int(f_.at("out_layer.weight").dims.at(0)); proj_n = int(f_.at("blocks.0.cross_attn.proj_linear.weight").dims.at(1)); if (in_n > 64 || out_n > 32 || (proj_n != 1024 && proj_n != 2048)) throw std::runtime_error(path + " has unexpected sizes");
        std::deque<std::future<Loaded>> ahead; int asked = 0; for (int i = 0; i < LAYERS; i++) { while (asked < LAYERS && ahead.size() < 4) { const int n = asked++; ahead.push_back(std::async(std::launch::async, [this, n, &summary] { return load("blocks." + std::to_string(n) + ".", summary); })); } Loaded l = ahead.front().get(); ahead.pop_front();
            Layer y; int k = 0; for (Int8* m : {&y.qkv, &y.o, &y.q, &y.co, &y.proj, &y.up, &y.down}) { *m = {mem_.put<int8_t>(l.m[k].w), mem_.put<float>(l.m[k].scale)}; k++; }
            y.fixed = mem_.put<float>(l.fixed); y.up_bias = mem_.put<float>(l.up_bias); y.kv = mem_.put<float>(l.kv); y.turn = mem_.dev<float>(8 * W3); y.mod = std::move(l.mod); y.o_bias = std::move(l.o_bias); y.down_bias = std::move(l.down_bias); y.bound = l.bound; layers_.push_back(std::move(y)); }
        const auto thin = [&](const std::string& n, int N, int K, int KP, int NP) { auto w = vec(n + ".weight", size_t(N) * K); std::vector<float> p(size_t(NP) * KP, 0.0f); for (int r = 0; r < N; r++) std::copy_n(&w[size_t(r) * K], K, &p[size_t(r) * KP]); return mem_.put<half>(pack_half(p.data(), NP, KP, false)); };
        in_row_ = (in_n + 15) / 16 * 16; out_row_ = (out_n + 15) / 16 * 16; in_ = thin("input_layer", W3, in_n, in_row_, W3); out_ = thin("out_layer", out_n, W3, W3, out_row_); in_bias_ = mem_.put<float>(vec("input_layer.bias", W3)); auto b = vec("out_layer.bias", out_n); b.resize(out_row_, 0.0f); out_bias_ = mem_.put<float>(b);
        for (int i = 0; i < 2; i++) { const std::string n = "t_embedder.mlp." + std::to_string(i * 2); time_[i] = {vec(n + ".weight", size_t(W3) * (i ? W3 : 256)), vec(n + ".bias", W3)}; } time_[2] = {vec("adaLN_modulation.1.weight", size_t(6) * W3 * W3), vec("adaLN_modulation.1.bias", 6 * W3)}; ones_ = mem_.put<float>(std::vector<float>(W3, 1.0f)); zeros_ = mem_.put<float>(std::vector<float>(W3, 0.0f));
    }
    int in_n, out_n, proj_n;
    size_t vram() const { return mem_.used + (room_ ? room_->used : 0); }
    // Where the tokens are, and what the pictures say there: proj [token][proj_n].
    void place(const std::vector<Spot>& at, const std::vector<float>& proj) {
        n_ = int(at.size()); if (!n_ || proj.size() != size_t(n_) * proj_n) throw std::runtime_error("the pictures' rows do not fit the tokens"); PS_ = (n_ + PAD - 1) / PAD * PAD; room_.reset(); room_ = std::make_unique<Memory>(q_); Memory& m = *room_; const size_t S = PS_, B = std::min<size_t>(S, ROOM);
        x_ = m.dev<float>(S * W3); qs_ = m.dev<half>(S * W3); ks_ = m.dev<half>(S * W3); vs_ = m.dev<bf16>(S * W3); a_ = m.dev<half>(S * W3); y_ = m.dev<half>(B * F3); bytes_ = m.dev<int8_t>(B * F3); scale_ = m.dev<float>(B); seen_ = m.dev<int8_t>(S * proj_n); seen_scale_ = m.dev<float>(S);
        std::vector<float> r(S * 128, 0.0f); spread(n_, [&](size_t t) { float* o = &r[t * 128]; const int p[3] = {at[t].x, at[t].y, at[t].z}; for (int j = 0; j < 64; j++) { const double a = j < 63 ? p[j / 21] * std::pow(10000.0, -(j % 21) / 21.0) : 0.0; o[j] = float(std::cos(a)); o[64 + j] = float(std::sin(a)); } }); rope_ = m.put<float>(r);
        std::vector<sycl::half> h(B * proj_n); for (size_t t0 = 0; t0 < S; t0 += B) { const size_t T = std::min(B, S - t0), have = t0 < size_t(n_) ? std::min(T, n_ - t0) : 0; std::fill(h.begin(), h.end(), sycl::half(0.0f)); for (size_t i = 0; i < have * proj_n; i++) h[i] = proj[t0 * proj_n + i]; q_.memcpy(y_, h.data(), T * proj_n * 2).wait_and_throw();
            if (proj_n == 2048) quantize<2048, 0, half, true>(q_, y_, nullptr, nullptr, int(T), seen_ + t0 * proj_n, seen_scale_ + t0); else quantize<1024, 0, half, true>(q_, y_, nullptr, nullptr, int(T), seen_ + t0 * proj_n, seen_scale_ + t0); q_.wait_and_throw(); }
    }
    // The time of the next run(), 0 to 1.
    void time(double t) {
        std::vector<float> e(256); for (int j = 0; j < 128; j++) { const double a = 1000.0 * t * std::pow(10000.0, -j / 128.0); e[j] = float(std::cos(a)); e[128 + j] = float(std::sin(a)); }
        const auto silu = [](std::vector<float> v) { for (auto& f : v) f /= 1.0f + std::exp(-f); return v; }; const auto s = linear(time_[2], silu(linear(time_[1], silu(linear(time_[0], e)))));
        turns_.resize(size_t(LAYERS) * 8 * W3); q_.wait_and_throw(); for (int i = 0; i < LAYERS; i++) { const Layer& l = layers_[i]; float* c = &turns_[size_t(i) * 8 * W3]; for (int d = 0; d < W3; d++) { const auto g = [&](int k) { return l.mod[k * W3 + d] + s[k * W3 + d]; }; c[d] = 1.0f + g(1); c[W3 + d] = g(0); c[2 * W3 + d] = g(2); c[3 * W3 + d] = g(2) * l.o_bias[d]; c[4 * W3 + d] = 1.0f + g(4); c[5 * W3 + d] = g(3); c[6 * W3 + d] = g(5); c[7 * W3 + d] = g(5) * l.down_bias[d]; } q_.memcpy(l.turn, c, 8 * W3 * 4); }
    }
    // x: [token][in_n]; returns the direction, [token][out_n]. blind: as if there were no pictures. Empty if go() says no.
    std::vector<float> run(const std::vector<float>& x, bool blind, const std::function<bool()>& go = {}, int layers = LAYERS) {
        if (x.size() != size_t(n_) * in_n) throw std::runtime_error("the input does not fit the tokens"); const int S = PS_, B = std::min(S, ROOM); std::vector<sycl::half> h(size_t(B) * in_row_);
        for (int t0 = 0; t0 < S; t0 += B) { const int T = std::min(B, S - t0); std::fill(h.begin(), h.end(), sycl::half(0.0f)); for (int t = t0; t < std::min(t0 + T, n_); t++) for (int c = 0; c < in_n; c++) h[size_t(t - t0) * in_row_ + c] = x[size_t(t) * in_n + c]; q_.memcpy(a_, h.data(), size_t(T) * in_row_ * 2).wait_and_throw(); dense<Out::Float>(q_, in_, in_bias_, a_, in_row_, W3, T, x_ + size_t(t0) * W3); }
        for (int i = 0; i < layers; i++) { if (go && !go()) { q_.wait_and_throw(); return {}; } layer(layers_[i], blind); if (S > 2048 || i % 8 == 7) q_.wait_and_throw(); }
        std::vector<float> o(size_t(n_) * out_n), v(size_t(B) * out_row_); float* room = reinterpret_cast<float*>(y_);
        for (int t0 = 0; t0 < S; t0 += B) { const int T = std::min(B, S - t0); to_half<2>(q_, x_ + size_t(t0) * W3, ones_, zeros_, W3, T, a_); dense<Out::Float>(q_, out_, out_bias_, a_, W3, out_row_, T, room); q_.memcpy(v.data(), room, size_t(T) * out_row_ * 4).wait_and_throw(); for (int t = t0; t < std::min(t0 + T, n_); t++) for (int c = 0; c < out_n; c++) { const float r = v[size_t(t - t0) * out_row_ + c]; if (!std::isfinite(r)) throw std::runtime_error("the 3D model left the range of numbers"); o[size_t(t) * out_n + c] = r; } }
        q_.throw_asynchronous(); return o;
    }
private:
    void layer(const Layer& l, bool blind) {
        const int S = PS_; const size_t D = W3; const auto parts = [&](auto&& f) { for (int t0 = 0; t0 < S; t0 += ROOM) f(t0, std::min(ROOM, S - t0)); }; const float *turn = l.turn, *fixed = l.fixed;
        parts([&](int t0, int T) { quantize<W3, 2, float>(q_, x_ + t0 * D, turn, turn + D, T, bytes_, scale_); matrix<W3, Tail::Store>(q_, l.qkv.w, l.qkv.s, 3 * W3, bytes_, scale_, T, y_); heads_at<H3, 128, true, false>(q_, y_, fixed, fixed + 3 * D, fixed + 4 * D, rope_, t0, T, S, qs_, ks_, vs_); });
        const int all = H3 * (S / 64), some = std::max(1, std::min(all, (1 << 24) / S)); for (int g = 0; g < all; g += some) { const int k = std::min(some, all - g); if (l.bound) attention<true, false, H3>(q_, qs_, ks_, vs_, n_, S, a_, nullptr, 1, nullptr, g, k); else attention<false, false, H3>(q_, qs_, ks_, vs_, n_, S, a_, nullptr, 1, nullptr, g, k); }
        parts([&](int t0, int T) { float* x = x_ + t0 * D; quantize<W3, 0, half>(q_, a_ + t0 * D, nullptr, nullptr, T, bytes_, scale_); matrix<W3, Tail::Join>(q_, l.o.w, l.o.s, W3, bytes_, scale_, T, x, turn + 2 * D);
            half* mine = a_ + t0 * D; quantize<W3, 2, float>(q_, x, fixed + 7 * D, fixed + 8 * D, T, bytes_, scale_); matrix<W3, Tail::Store>(q_, l.q.w, l.q.s, W3, bytes_, scale_, T, y_); ask(q_, y_, fixed + 6 * D, fixed + 5 * D, l.kv + (blind ? 2 * SUMMARY * D : 0), T, mine);
            quantize<W3, 0, half>(q_, mine, nullptr, nullptr, T, bytes_, scale_); matrix<W3, Tail::Join>(q_, l.co.w, l.co.s, W3, bytes_, scale_, T, x, fixed + 9 * D);  // the bias behind the ones holds the projection's as well
            if (!blind) { const int8_t* p = seen_ + size_t(t0) * proj_n; if (proj_n == 2048) matrix<2048, Tail::Join>(q_, l.proj.w, l.proj.s, W3, p, seen_scale_ + t0, T, x, ones2()); else matrix<1024, Tail::Join>(q_, l.proj.w, l.proj.s, W3, p, seen_scale_ + t0, T, x, ones2()); }
            quantize<W3, 2, float>(q_, x, turn + 4 * D, turn + 5 * D, T, bytes_, scale_); matrix<W3, Tail::Gelu>(q_, l.up.w, l.up.s, F3, bytes_, scale_, T, y_, l.up_bias); quantize<F3, 0, half>(q_, y_, nullptr, nullptr, T, bytes_, scale_); matrix<F3, Tail::Join>(q_, l.down.w, l.down.s, W3, bytes_, scale_, T, x, turn + 6 * D); });
    }
    const float* ones2() { if (!plain_) { std::vector<float> v(2 * W3, 0.0f); std::fill_n(v.begin(), W3, 1.0f); plain_ = mem_.put<float>(v); } return plain_; }
    struct Loaded { std::vector<Packed> m; std::vector<float> fixed, up_bias, kv, mod, o_bias, down_bias; bool bound; };
    Loaded load(const std::string& b, const std::vector<float>& summary) const {
        const size_t D = W3; Loaded l; const std::string s = b + "self_attn.", c = b + "cross_attn.cross_attn_block.", p = b + "cross_attn.proj_linear";
        l.m = {load_matrix(f_, s + "to_qkv", 3 * D, D), load_matrix(f_, s + "to_out", D, D), load_matrix(f_, c + "to_q", D, D), load_matrix(f_, c + "to_out", D, D), load_matrix(f_, p, D, proj_n), load_matrix(f_, b + "mlp.mlp.0", F3, D), load_matrix(f_, b + "mlp.mlp.2", D, F3)};
        const auto add = [&](const std::string& n, size_t k, float f = 1.0f) { auto v = vec(n, k); for (auto& x : v) x *= f; l.fixed.insert(l.fixed.end(), v.begin(), v.end()); }; const float root = 0.08838834764831845f;
        add(s + "to_qkv.bias", 3 * D); add(s + "q_rms_norm.gamma", D, root); add(s + "k_rms_norm.gamma", D); add(c + "q_rms_norm.gamma", D, root); add(c + "to_q.bias", D); add(b + "norm2.weight", D); add(b + "norm2.bias", D); l.fixed.insert(l.fixed.end(), D, 1.0f); { const auto x = vec(c + "to_out.bias", D), y = vec(p + ".bias", D); for (size_t i = 0; i < D; i++) l.fixed.push_back(x[i] + y[i]); }
        l.up_bias = vec(b + "mlp.mlp.0.bias", F3); l.down_bias = vec(b + "mlp.mlp.2.bias", D); l.o_bias = vec(s + "to_out.bias", D); l.mod = vec(b + "modulation", 6 * D); float worst = 0; for (int h = 0; h < H3; h++) { float t[2] = {0, 0}; for (int k = 0; k < 2; k++) for (int i = 0; i < HD; i++) t[k] = std::max(t[k], std::fabs(l.fixed[(3 + k) * D + h * HD + i])); worst = std::max(worst, t[0] * t[1] * HD); } l.bound = worst < 60;
        // The summary's keys and values never change, nor do those without pictures, which are the bias alone.
        const auto w = f_.bytes(c + "to_kv.weight"); const auto ws = f_.floats(c + "to_kv.weight_scale"), bi = vec(c + "to_kv.bias", 2 * D), g = vec(c + "k_rms_norm.gamma", D); if (w.size() != 2 * D * 1024 || ws.size() != 2 * D) throw std::runtime_error(c + "to_kv has an unexpected size");
        std::vector<float> r = summary; for (size_t at = 0; at < r.size(); at += 256) for (int e = 1; e < 256; e *= 4) for (int i = 0; i < 256; i++) if (!(i / e % 4)) { float *v = &r[at + i], a = v[0], b1 = v[e], c1 = v[2 * e], d = v[3 * e], t = (a + b1 + c1 + d) / 2; v[0] = t - d; v[e] = t - c1; v[2 * e] = t - b1; v[3 * e] = t - a; }
        l.kv.resize(4 * SUMMARY * D); for (int blind = 0; blind < 2; blind++) for (int t = 0; t < SUMMARY; t++) { float* o = &l.kv[size_t(blind * SUMMARY + t) * 2 * D]; for (size_t n = 0; n < 2 * D; n++) { float v = 0; if (!blind) for (int k = 0; k < 1024; k++) v += w[n * 1024 + k] * r[t * 1024 + k]; o[n] = v * ws[n] + bi[n]; }
            for (int h = 0; h < H3; h++) { double e = 1e-12; for (int i = 0; i < HD; i++) e += double(o[h * HD + i]) * o[h * HD + i]; const float f = float(std::sqrt(HD / e)); for (int i = 0; i < HD; i++) o[h * HD + i] *= f * g[h * HD + i]; } }
        return l;
    }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    struct Wide { std::vector<float> w, b; }; Wide time_[3];
    static std::vector<float> linear(const Wide& m, const std::vector<float>& x) { std::vector<float> y(m.b); const size_t K = x.size(); spread(y.size(), [&](size_t r) { const float* w = &m.w[r * K]; float s = 0; for (size_t k = 0; k < K; k++) s += w[k] * x[k]; y[r] += s; }); return y; }
    sycl::queue q_; Memory mem_; SafeTensors f_; std::unique_ptr<Memory> room_; std::vector<Layer> layers_; std::vector<float> turns_; int n_ = 0, PS_ = 0, in_row_, out_row_; half *in_, *out_, *qs_, *ks_, *a_, *y_; bf16* vs_; float *in_bias_, *out_bias_, *ones_, *zeros_, *plain_ = nullptr, *x_, *scale_, *seen_scale_, *rope_; int8_t *bytes_, *seen_;
};
} // namespace b4a::pixal
