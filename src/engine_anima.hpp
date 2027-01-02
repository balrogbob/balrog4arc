// Anima's transformer from its .safetensors file: noise and a prompt's rows in, the direction to move the picture out. 28 blocks of width 2048 over the picture's tokens (2 x 2 values of the
// latent picture each): attention among them, attention to the prompt, and a feed-forward, each behind a norm that the step's time shifts and scales. The forward pass follows
// kohya-ss/sd-scripts' anima_models.py (Apache-2.0, after NVIDIA's Cosmos-Predict2); the kernels are those of MOSS-Image, ACE-Step and Pixal3D here.
// The file holds bf16. Its matrices are turned and rounded to int8 when they are loaded (ace::big_matrix), or kept as fp16 (wide).
#pragma once
#include "control_anima.hpp"
#include "engine_ace.hpp"
#include "kernels_pixal.hpp"
#include "text_anima.hpp"

namespace b4a::anima {
using namespace moss;
constexpr int AD = 2048, AH = 16, AF = 8192, AL = 28, LOW_RANK = 256, SPOT = 64;

// A prompt as keys and values for all layers.
struct Prompt { std::unique_ptr<Memory> mem; std::vector<half*> k; std::vector<bf16*> v; int n = 0; };

using Controls = std::vector<std::pair<Control*, float>>;  // control files that looked at their pictures, and how strongly they steer

class Engine {
protected:
    struct Layer { ace::Big qkv, o, cq, ckv, co, up, down; float *qw, *kw, *cqw, *ckw; bool bound, cbound; }; struct Shift { std::vector<float> a, b; };
public:
    // loras: LoRAs with their strengths, added to the weights while they are loaded.
    Engine(sycl::queue q, const std::string& path, int most_tokens, bool wide, const std::vector<std::pair<const Lora*, float>>& loras = {}) : q_(std::move(q)), mem_(q_), f_(path), wide_(wide), most_(pad(most_tokens)) {
        f_.prefix = f_.find("net.x_embedder.proj.1.weight") ? "net." : f_.find("model.diffusion_model.x_embedder.proj.1.weight") ? "model.diffusion_model." : ""; if (!f_.find("llm_adapter.embed.weight") || !f_.find("blocks.27.cross_attn.q_proj.weight") || f_.find("blocks.28.mlp.layer1.weight")) throw std::runtime_error(path + " is not an Anima model");
        if (!loras.empty()) f_.change = [loras](const std::string& name, const SafeTensor& t, std::vector<float>& v) { const std::string tail = ".weight"; if (t.dims.size() != 2 || name.size() < tail.size() || name.compare(name.size() - tail.size(), tail.size(), tail)) return;
            for (auto& [lora, strength] : loras) if (auto* d = lora->find(name.substr(0, name.size() - tail.size()))) { const size_t N = t.dims[0], K = t.dims[1], R = d->rank; const auto a = lora->down(*d), b = lora->up(*d); if (a.size() != R * K || b.size() != N * R) throw std::runtime_error("the LoRA's " + d->down + " has an unexpected size");
                const float s = strength * d->scale; spread(N, [&](size_t n) { float* y = &v[n * K]; for (size_t r = 0; r < R; r++) { const float f = b[n * R + r] * s; const float* x = &a[r * K]; for (size_t k = 0; k < K; k++) y[k] += f * x[k]; } }); } };
        for (int i = 0; i < AL; i++) { const std::string p = "blocks." + std::to_string(i) + ".", s = p + "self_attn.", c = p + "cross_attn."; Layer l; const auto big = [&](const std::vector<std::pair<std::string, size_t>>& parts, size_t K) { return ace::big_matrix(mem_, f_, parts, K, wide_); };
            l.qkv = big({{s + "q_proj", AD}, {s + "k_proj", AD}, {s + "v_proj", AD}}, AD); l.o = big({{s + "output_proj", AD}}, AD); l.cq = big({{c + "q_proj", AD}}, AD); l.ckv = big({{"", AD}, {c + "k_proj", AD}, {c + "v_proj", AD}}, TD); l.co = big({{c + "output_proj", AD}}, AD); l.up = big({{p + "mlp.layer1", AF}}, AD); l.down = big({{p + "mlp.layer2", AD}}, AF);
            l.bound = norms(s, l.qw, l.kw); l.cbound = norms(c, l.cqw, l.ckw); layers_.push_back(l);
            for (const char* n : {"self_attn", "cross_attn", "mlp"}) { const std::string a = p + "adaln_modulation_" + n; shifts_.push_back({ace::checked(f_, a + ".1.weight", size_t(LOW_RANK) * AD), ace::checked(f_, a + ".2.weight", size_t(3) * AD * LOW_RANK)}); } }
        shifts_.push_back({ace::checked(f_, "final_layer.adaln_modulation.1.weight", size_t(LOW_RANK) * AD), ace::checked(f_, "final_layer.adaln_modulation.2.weight", size_t(2) * AD * LOW_RANK)});
        time1_ = ace::checked(f_, "t_embedder.1.linear_1.weight", size_t(AD) * AD); time2_ = ace::checked(f_, "t_embedder.1.linear_2.weight", size_t(3) * AD * AD); time_norm_ = ace::checked(f_, "t_embedding_norm.weight", AD);
        { const auto w = ace::checked(f_, "x_embedder.proj.1.weight", size_t(AD) * (SPOT + 4)); std::vector<float> v(size_t(AD) * SPOT); for (size_t r = 0; r < AD; r++) std::copy_n(&w[r * (SPOT + 4)], SPOT, &v[r * SPOT]); in_ = mem_.put<half>(pack_half(v.data(), AD, SPOT, false)); }  // the last four see the mask of a border, which is never there
        out_ = mem_.put<half>(pack_half(ace::checked(f_, "final_layer.linear.weight", size_t(SPOT) * AD).data(), SPOT, AD, false));
        const size_t S = size_t(most_); x_ = mem_.dev<float>(S * AD); a_ = mem_.dev<half>(S * AD); y_ = mem_.dev<half>(S * AF); qs_ = mem_.dev<half>(S * AD); ks_ = mem_.dev<half>(S * AD); vs_ = mem_.dev<bf16>(S * AD); scale_ = mem_.dev<float>(S); bytes_ = mem_.dev<int8_t>(S * AF * (wide_ ? 2 : 1)); latent_ = mem_.dev<float>(S * SPOT); turn_ = mem_.dev<float>(TURN);
        zeros_ = mem_.put<float>(std::vector<float>(3 * AD, 0.0f)); ones_ = mem_.put<float>(std::vector<float>(AD, 1.0f)); q_.wait_and_throw();
    }
    static std::vector<std::string> names() {  // the matrices that a LoRA may change
        std::vector<std::string> o; for (int i = 0; i < AL; i++) { const std::string p = "blocks." + std::to_string(i) + "."; for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.output_proj", "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.output_proj", "mlp.layer1", "mlp.layer2", "adaln_modulation_self_attn.1", "adaln_modulation_self_attn.2", "adaln_modulation_cross_attn.1", "adaln_modulation_cross_attn.2", "adaln_modulation_mlp.1", "adaln_modulation_mlp.2"}) o.push_back(p + n); }
        for (int i = 0; i < 6; i++) { const std::string p = "llm_adapter.blocks." + std::to_string(i) + "."; for (const char* n : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "cross_attn.q_proj", "cross_attn.k_proj", "cross_attn.v_proj", "cross_attn.o_proj", "mlp.0", "mlp.2"}) o.push_back(p + n); }
        for (const char* n : {"llm_adapter.out_proj", "x_embedder.proj.1", "t_embedder.1.linear_1", "t_embedder.1.linear_2", "final_layer.linear", "final_layer.adaln_modulation.1", "final_layer.adaln_modulation.2"}) o.push_back(n); return o; }
    size_t vram() const { return mem_.used; }
    int most() const { return most_; }
    int tokens() const { return pad(h_ * w_); }  // of a picture, with what fills up the last group
    const SafeTensors& file() const { return f_; }
    std::vector<float> seen;  // for tests: the picture's rows behind layer `watch`
    int watch = -1;

    // rows: the text adapter's, [n][1024]. The model was trained with at least 512 of them, the missing ones all zeros; those take part in the attention.
    Prompt prompt(const std::vector<float>& rows) {
        const int n = int(rows.size() / TD), K = std::max(pad(n), pad(TEXTS)); if (n < 1 || K > most_) throw std::runtime_error("the prompt is empty or too long"); Prompt p; p.n = K; p.mem = std::make_unique<Memory>(q_); std::vector<sycl::half> h(size_t(K) * TD, sycl::half(0.0f)); for (size_t i = 0; i < rows.size(); i++) h[i] = rows[i]; q_.memcpy(a_, h.data(), h.size() * 2).wait_and_throw();
        std::vector<float> still(size_t(K) * 128, 0.0f); for (size_t t = 0; t < size_t(K); t++) std::fill_n(&still[t * 128], 64, 1.0f); const float* rope = p.mem->put<float>(still);
        for (auto& l : layers_) { p.k.push_back(p.mem->dev<half>(size_t(K) * AD)); p.v.push_back(p.mem->dev<bf16>(size_t(K) * AD)); multiply<TD, Tail::Store>(l.ckv, a_, nullptr, nullptr, K, y_); pixal::heads_at<AH, 128, true, true>(q_, y_, zeros_, l.ckw, l.ckw, rope, 0, K, K, qs_, p.k.back(), p.v.back()); }
        q_.wait_and_throw(); q_.throw_asynchronous(); return p;
    }
    // The size of the pictures to come, in tokens, and the times (0 .. 1) of their steps.
    void size(int h, int w) { if (h < 1 || w < 1 || h > 256 || w > 256 || pad(h * w) > most_) throw std::runtime_error("the picture takes " + std::to_string(h * w) + " tokens, more than the " + std::to_string(most_) + " there is room for"); h_ = h; w_ = w; rope_.reset(); rope_ = std::make_unique<Memory>(q_); turns_ = rope_->put<float>(positions(h, w, pad(h * w))); }
    void times(const std::vector<float>& t) {
        steps_.assign(t.size(), {}); for (size_t s = 0; s < t.size(); s++) { std::vector<float> e(AD); for (int j = 0; j < AD / 2; j++) { const double a = double(t[s]) * std::pow(10000.0, -j / double(AD / 2)); e[j] = float(std::cos(a)); e[AD / 2 + j] = float(std::sin(a)); }
            const auto all = linear(time2_, silu(linear(time1_, e, AD)), 3 * AD); double m = 0; for (float v : e) m += double(v) * v; const float r = float(1 / std::sqrt(m / AD + 1e-6)); for (int k = 0; k < AD; k++) e[k] *= r * time_norm_[k]; e = silu(std::move(e));
            auto& o = steps_[s]; o.resize(TURN); spread(shifts_.size(), [&](size_t i) { const bool last = i + 1 == shifts_.size(); const size_t N = last ? 2 : 3; auto v = plain(shifts_[i].b, plain(shifts_[i].a, e, LOW_RANK), N * AD); for (size_t k = 0; k < v.size(); k++) v[k] += all[k]; for (size_t k = 0; k < AD; k++) v[AD + k] += 1.0f; std::copy(v.begin(), v.end(), &o[i * 3 * AD]); }); }  // [norm][shift, 1 + scale, gate]
    }
    // latent, out: [16][2 h][2 w].
    void step(const float* latent, const Prompt& p, size_t which, float* out, const Controls& controls = {}) {
        const int P = h_ * w_, S = pad(P); const size_t W = size_t(w_) * 2, H = size_t(h_) * 2; if (!P) throw std::runtime_error("no size was set"); std::vector<sycl::half> in(size_t(S) * SPOT, sycl::half(0.0f));
        for (int t = 0; t < P; t++) for (int c = 0; c < 16; c++) for (int k = 0; k < 4; k++) in[size_t(t) * SPOT + c * 4 + k] = latent[(c * H + t / w_ * 2 + k / 2) * W + t % w_ * 2 + k % 2];
        q_.wait_and_throw(); q_.memcpy(turn_, steps_.at(which).data(), TURN * 4); q_.memcpy(a_, in.data(), in.size() * 2).wait_and_throw(); dense<Out::Float>(q_, in_, nullptr, a_, SPOT, AD, S, x_);
        for (int i = 0; i < AL; i++) { const Layer& l = layers_[i]; const float *s = turn_ + size_t(i) * 9 * AD, *c = s + 3 * AD, *f = c + 3 * AD; const size_t D = AD; const auto steer = [&](Control::Place place, const float* shift, int YR) { bool any = false; for (auto& [control, strength] : controls) if (control->at(i, place)) { if (!any) to_half<2>(q_, x_, shift + D, shift, AD, S, a_); any = true; control->add(i, place, a_, S, strength, y_, YR); } };
            multiply<AD, Tail::Store>(l.qkv, x_, s + D, s, S, y_); steer(Control::Self, s, 3 * AD); pixal::heads_at<AH, 128, true, true>(q_, y_, zeros_, l.qw, l.kw, turns_, 0, S, S, qs_, ks_, vs_); attend(l.bound, ks_, vs_, P, S, S); multiply<AD, Tail::Add>(l.o, a_, nullptr, nullptr, S, x_, s + 2 * D);
            multiply<AD, Tail::Store>(l.cq, x_, c + D, c, S, y_); steer(Control::Cross, c, AD); ace::queries(q_, y_, AD, l.cqw, nullptr, S, qs_); attend(l.cbound, p.k[i], p.v[i], p.n, p.n, S); multiply<AD, Tail::Add>(l.co, a_, nullptr, nullptr, S, x_, c + 2 * D);
            multiply<AD, Tail::Store>(l.up, x_, f + D, f, S, y_); steer(Control::Forward, f, AF); pixal::gelu(q_, y_, size_t(S) * AF); multiply<AF, Tail::Add>(l.down, y_, nullptr, nullptr, S, x_, f + 2 * D);
            if (i == watch) { seen.resize(size_t(P) * AD); q_.memcpy(seen.data(), x_, seen.size() * 4).wait_and_throw(); } }
        const float* f = turn_ + size_t(AL) * 9 * AD; to_half<2>(q_, x_, f + AD, f, AD, S, a_); dense<Out::Float>(q_, out_, nullptr, a_, AD, SPOT, S, latent_); std::vector<float> o(size_t(S) * SPOT); q_.memcpy(o.data(), latent_, o.size() * 4).wait_and_throw(); q_.throw_asynchronous();
        for (int t = 0; t < P; t++) for (int k = 0; k < 4; k++) for (int c = 0; c < 16; c++) out[(c * H + t / w_ * 2 + k / 2) * W + t % w_ * 2 + k % 2] = o[size_t(t) * SPOT + k * 16 + c];
    }
protected:  // the trainer builds on it
    static constexpr size_t TURN = size_t(AL * 9 + 2) * AD;
    static int pad(int n) { return (n + PAD - 1) / PAD * PAD; }
    template <int K, Tail F, class In> void multiply(const ace::Big& m, const In* x, const float* mul, const float* add, int T, void* out, const float* gate = nullptr) {  // the matrix behind the norm, if x is float, or alone
        constexpr bool N = std::is_same_v<In, float>; if (m.s) { quantize<K, N ? 2 : 0, In>(q_, x, mul, add, T, bytes_, scale_); matrix<K, F>(q_, static_cast<const int8_t*>(m.w), m.s, m.N, bytes_, scale_, T, out, gate); return; }
        half* room = reinterpret_cast<half*>(bytes_); const half* from; if constexpr (N) { to_half<2>(q_, x, mul, add, K, T, a_); from = a_; } else from = x; ace::lay<K, false, half>(q_, from, nullptr, nullptr, T, room); ace::matrix16<K, F>(q_, static_cast<const half*>(m.w), m.N, room, T, out, gate);
    }
    // n of the KS keys count. A long attention goes in parts, so that none of them holds the card for too long.
    void attend(bool bound, const half* k, const bf16* v, int n, int KS, int S) { const int all = AH * (S / 64), some = std::max(1, std::min(all, (1 << 24) / KS)); for (int g = 0; g < all; g += some) { const int c = std::min(some, all - g); if (bound) attention<true, false, AH>(q_, qs_, k, v, n, KS, a_, nullptr, 1, nullptr, g, c, S); else attention<false, false, AH>(q_, qs_, k, v, n, KS, a_, nullptr, 1, nullptr, g, c, S); } }
    // The factors of queries and keys for every head, and whether they keep every score below 60.
    bool norms(const std::string& p, float*& qw, float*& kw) { const auto a = ace::checked(f_, p + "q_norm.weight", HD), b = ace::checked(f_, p + "k_norm.weight", HD); float x = 0, y = 0; std::vector<float> u, v; for (float t : a) x = std::max(x, std::fabs(t)); for (float t : b) y = std::max(y, std::fabs(t)); for (int h = 0; h < AH; h++) { for (float t : a) u.push_back(t * 0.08838834764831845f); v.insert(v.end(), b.begin(), b.end()); } qw = mem_.put<float>(u); kw = mem_.put<float>(v); return double(x) * y * std::sqrt(double(HD)) < 60; }
    // 22 channels turn with the time, which stands still, 21 with the row and 21 with the column. Rows and columns count slower than usual: the model was made for larger pictures than its base.
    static std::vector<float> positions(int h, int w, int S) {
        std::vector<float> r(size_t(S) * 128, 0.0f); const double theta = 10000.0 * std::pow(4.0, 42.0 / 40.0); for (int t = 0; t < S; t++) for (int k = 0; k < 64; k++) { const int y = t < h * w ? t / w : 0, x = t < h * w ? t % w : 0; const double a = k < 22 ? 0.0 : k < 43 ? y * std::pow(theta, -2.0 * (k - 22) / 42.0) : x * std::pow(theta, -2.0 * (k - 43) / 42.0); r[size_t(t) * 128 + k] = float(std::cos(a)); r[size_t(t) * 128 + 64 + k] = float(std::sin(a)); } return r; }
    static std::vector<float> silu(std::vector<float> v) { for (float& f : v) f /= 1.0f + std::exp(-f); return v; }
    static float dot(const float* a, const float* b, size_t K) { float s = 0; for (size_t k = 0; k < K; k++) s += a[k] * b[k]; return s; }
    static std::vector<float> linear(const std::vector<float>& w, const std::vector<float>& x, size_t N) { std::vector<float> y(N); const size_t K = x.size(); spread(N / 64, [&](size_t g) { for (size_t r = g * 64; r < g * 64 + 64; r++) y[r] = dot(&w[r * K], x.data(), K); }); return y; }
    static std::vector<float> plain(const std::vector<float>& w, const std::vector<float>& x, size_t N) { std::vector<float> y(N); const size_t K = x.size(); for (size_t r = 0; r < N; r++) y[r] = dot(&w[r * K], x.data(), K); return y; }
    sycl::queue q_; Memory mem_; SafeTensors f_; const bool wide_; const int most_; std::vector<Layer> layers_; std::vector<Shift> shifts_; std::vector<float> time1_, time2_, time_norm_; std::vector<std::vector<float>> steps_; int h_ = 0, w_ = 0; std::unique_ptr<Memory> rope_; const float* turns_ = nullptr;
    half *in_, *out_, *a_, *y_, *qs_, *ks_; bf16* vs_; float *x_, *scale_, *latent_, *turn_, *zeros_, *ones_; int8_t* bytes_;
};
} // namespace b4a::anima
