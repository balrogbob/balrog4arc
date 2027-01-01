// MOSS-Image without a graphics card: the image model, its prompt reader and its image decoder on the CPU. The same steps as engine_moss.hpp, text_qwen35.hpp
// and vae_flux2.hpp, with the same int8 weights, but 32-bit floats wherever those use 16.
#pragma once
#include <memory>
#include "blend_moss.hpp"
#include "cpu_moss.hpp"
#include "lora_moss.hpp"
#include "vae_names.hpp"

namespace b4a::moss::cpu {
class Base {
protected:
    Base(Threads& t, const std::string& path, const std::string& second = "", float share = 0) : t_(t), f_(path, second, share) { if (b4a::cpu::isa() == b4a::cpu::Isa::None) throw std::runtime_error("this CPU has no AVX2 and FMA, which pictures on the CPU need"); }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    Bytes bytes(const std::string& n, size_t N, size_t K) { auto b = load_bytes(f_, n, N, K); used_ += b.size(); return b; }
    Threads& t_; Weights f_; size_t used_ = 0;
public:
    size_t vram() const { return used_; }  // RAM, here
};

class Engine : public Base {
    static constexpr size_t D = 3072, FF = 8192, H = 24, HD = 128, TEXT = 4096; static constexpr int LAYERS = 42, LATENT = 128;
    struct Low { Bytes a, b; }; struct Layer { Bytes qkv, o, up, down; Low lqkv, lo, lup, ldown; std::vector<float> n1, n2, qw, kw; };
    struct Dense { Floats w; std::vector<float> b; }; struct Two { std::vector<float> n1, n2, qw, kw; };
public:
    using Context = Threads; struct Prompt { int n = 0, h = 0, w = 0, rh = 0, rw = 0; std::vector<float> rows, rope; };
    Engine(Threads& t, const std::string& path, int most, const std::string& second = "", float share = 0) : Base(t, path, second, share), most_(most) {
        if (!moss_names(f_)) throw std::runtime_error(path + " is not a MOSS-Image model with joined int8 matrices");
        for (int i = 0; i < LAYERS; i++) { const std::string p = "layers." + std::to_string(i) + "."; Layer l; l.qkv = bytes(p + "proj.qkv", 3 * D, D); l.o = bytes(p + "proj.o", D, D); l.up = bytes(p + "proj.ffn_up_gate", 2 * FF, D); l.down = bytes(p + "proj.ffn_down", D, FF); l.n1 = vec(p + "norm1.weight", D); l.n2 = vec(p + "norm2.weight", D); norms(p, l.qw, l.kw); layers_.push_back(std::move(l)); }
        for (int i = 0; i < 2; i++) { const std::string p = "text_embedder.blocks." + std::to_string(i) + "."; Two b; b.n1 = vec(p + "norm1.weight", D); b.n2 = vec(p + "norm2.weight", D); norms(p, b.qw, b.kw); blocks_.push_back(std::move(b)); for (const char* n : {"qkv", "proj", "ffn_up", "ffn_gate", "ffn_down"}) dense(p + n); }
        for (const char* n : {"text_embedder.proj", "video_embedder", "final_linear_video", "time_embedding.0", "time_embedding.2", "shared_block_modulation", "video_head_modulation"}) dense(n); out_norm_ = vec("final_norm_video.weight", D);
    }
    int most() const { return most_; }
    bool loras(const std::vector<std::pair<const Lora*, float>>& set) {
        for (int i = 0; i < LAYERS; i++) { const std::string p = "layers." + std::to_string(i) + ".proj."; auto& l = layers_[i]; l.lqkv = low(set, {{p + "qkv", 0, 3 * D}, {p + "q", 0, D}, {p + "k", D, D}, {p + "v", 2 * D, D}}, 3 * D, D); l.lo = low(set, {{p + "o", 0, D}}, D, D); l.lup = low(set, {{p + "ffn_up_gate", 0, 2 * FF}}, 2 * FF, D); l.ldown = low(set, {{p + "ffn_down", 0, D}}, D, FF); }
        const Lora* own = nullptr; for (auto& [lora, s] : set) if (s != 0 && lora->wide()) own = lora; guide_in_ = {};
        bool text = false; for (auto& [name, m] : dense_) { const bool in = name == "video_embedder"; bool any = own && in; for (auto& [lora, s] : set) any |= s != 0 && lora->find(name); if (!any && !changed_[name]) continue; auto w = f_.floats(name + ".weight"); if (in) m.b = own ? own->way_in_bias() : vec(name + ".bias", D);
            if (own && in) { const auto all = own->way_in(); fits(all, w, m.b.size()); std::vector<float> maps(D * 2 * LATENT); for (size_t n = 0; n < D; n++) { std::copy_n(&all[n * 3 * LATENT], LATENT, &w[n * LATENT]); std::copy_n(&all[n * 3 * LATENT + LATENT], 2 * LATENT, &maps[n * 2 * LATENT]); } guide_in_ = pack_floats(maps.data(), D, 2 * LATENT); }
            for (auto& [lora, s] : set) if (auto* d = lora->find(name)) lora->add(*d, s, w.data(), int(m.w.N), int(m.w.K)); m.w = pack_floats(w.data(), m.w.N, m.w.K); changed_[name] = any; if (name.rfind("text_", 0) == 0) text = true; }
        steps_.clear(); return text;
    }
    Prompt prompt(const float* rows, int n, int h, int w, int rh = 0, int rw = 0) {
        if (n < 1 || h < 1 || w < 1 || h * w + rh * rw + n > most_) throw std::runtime_error("the picture and its prompt take " + std::to_string(h * w + rh * rw + n) + " tokens, more than the " + std::to_string(most_) + " there is room for");
        Prompt p; p.n = n; p.h = h; p.w = w; p.rh = rh; p.rw = rw; p.rope = positions(h, w, n, rh, rw); const auto rope = positions(0, 0, n); const size_t S = size_t(n); p.rows.resize(S * D); run("text_embedder.proj", rows, S, p.rows.data()); Block<float> y(S * D), q(S * 3 * D), a(S * D), u(S * FF), g(S * FF);
        for (int i = 0; i < 2; i++) { const std::string b = "text_embedder.blocks." + std::to_string(i) + "."; auto& l = blocks_[i];
            t_.run(S, [&](size_t t) { unit(&p.rows[t * D], l.n1.data(), nullptr, y + t * D, D); }); run(b + "qkv", y, S, q); look(q, l.qw, l.kw, rope, S, a); run(b + "proj", a, S, y); t_.run(S, [&](size_t t) { for (size_t k = 0; k < D; k++) p.rows[t * D + k] += y[t * D + k]; unit(&p.rows[t * D], l.n2.data(), nullptr, y + t * D, D); });
            run(b + "ffn_up", y, S, u); run(b + "ffn_gate", y, S, g); t_.run(S, [&](size_t t) { situ(u + t * FF, g + t * FF, u + t * FF, FF); }); run(b + "ffn_down", u, S, y); t_.run(S, [&](size_t t) { for (size_t k = 0; k < D; k++) p.rows[t * D + k] += y[t * D + k]; }); }
        return p;
    }
    void times(const std::vector<float>& t) {
        steps_.assign(t.size(), {}); for (size_t i = 0; i < t.size(); i++) { std::vector<float> e(256), a(D), b(D); for (int j = 0; j < 128; j++) { const double x = double(t[i]) * 1000.0 * std::pow(10000.0, -j / 128.0); e[j] = float(std::cos(x)); e[128 + j] = float(std::sin(x)); }
            run("time_embedding.0", e.data(), 1, a.data()); silu(a.data(), D); run("time_embedding.2", a.data(), 1, b.data()); steps_[i].resize(8 * D); run("shared_block_modulation", b.data(), 1, &steps_[i][0]); run("video_head_modulation", b.data(), 1, &steps_[i][6 * D]); }
    }
    // As engine_moss.hpp's: a small picture that the steps look at.
    void reference(const float* latent, int rh, int rw, int h, int w, size_t which) {
        const size_t R = size_t(rh) * rw, L = R * 3 * D; if (!R) throw std::runtime_error("the reference picture has no size"); kept_.resize(L * LAYERS); begin(latent, R, R); layers(positions(h, w, 0, rh, rw, true), R, which, [&](size_t i) { std::memcpy(&kept_[i * L], y_, L * 4); }); rows_ = R;
    }
    void guide(const float* maps, int P) { guide_.clear(); if (!maps) return; if (!guide_in_.N) throw std::runtime_error("the control file for color and depth is not in use"); std::vector<float> in(size_t(P) * 2 * LATENT); for (size_t t = 0; t < size_t(P); t++) for (size_t k = 0; k < 2 * LATENT; k++) in[t * 2 * LATENT + k] = maps[k * P + t]; guide_.resize(size_t(P) * D); multiply(t_, guide_in_, in.data(), P, guide_.data()); }
    void step(const float* latent, const Prompt& p, size_t which, float* out, bool guided = false) {
        const size_t P = size_t(p.h) * p.w, R = size_t(p.rh) * p.rw, L = R * 3 * D, S = P + R + p.n; const auto& m = steps_.at(which); if (R && R != rows_) throw std::runtime_error("the reference picture is missing"); begin(latent, P, S); if (guided) for (size_t k = 0; k < guide_.size(); k++) x_[k] += guide_[k]; std::memcpy(x_ + (P + R) * D, p.rows.data(), p.rows.size() * 4);
        layers(p.rope, S, which, [&](size_t i) { if (R) std::memcpy(y_ + P * 3 * D, &kept_[i * L], L * 4); }); std::vector<float> f1(D);
        for (size_t k = 0; k < D; k++) f1[k] = out_norm_[k] * (1 + m[7 * D + k]); t_.run(P, [&](size_t t) { unit(x_ + t * D, f1.data(), &m[6 * D], a_ + t * D, D); }); std::vector<float> o(P * LATENT); run("final_linear_video", a_, P, o.data());
        for (size_t t = 0; t < P; t++) for (size_t k = 0; k < LATENT; k++) out[k * P + t] = o[t * LATENT + k];
    }
    double spent[3] = {};  // seconds in int8 products, attention, and all steps' LoRAs
private:
    void begin(const float* latent, size_t P, size_t S) { room(S); std::memset(x_, 0, S * D * 4); std::vector<float> in(P * LATENT); for (size_t t = 0; t < P; t++) for (size_t k = 0; k < LATENT; k++) in[t * LATENT + k] = latent[k * P + t]; run("video_embedder", in.data(), P, x_); }
    template <class F> void layers(const std::vector<float>& rope, size_t S, size_t which, const F& between) {
        const auto& m = steps_.at(which); const float *sa = &m[0], *ga = &m[2 * D], *sf = &m[3 * D], *gf = &m[5 * D]; std::vector<float> f1(D), f2(D); size_t i = 0;
        for (auto& l : layers_) { for (size_t k = 0; k < D; k++) { f1[k] = l.n1[k] * (1 + m[D + k]); f2[k] = l.n2[k] * (1 + m[4 * D + k]); }
            enter(f1.data(), sa, S); matrix(l.qkv, l.lqkv, S, y_); between(i++); look(y_, l.qw, l.kw, rope, S, a_); squeeze(a_, D, S); matrix(l.o, l.lo, S, y_); leave(ga, S);
            enter(f2.data(), sf, S); matrix(l.up, l.lup, S, y_); t_.run(S, [&](size_t t) { situ(y_ + t * 2 * FF, y_ + t * 2 * FF + FF, g_ + t * FF, FF); }); squeeze(g_, FF, S); matrix(l.down, l.ldown, S, y_); leave(gf, S); }
    }
    Floats guide_in_; std::vector<float> guide_;  // a control file's way in for the two maps, and what it makes of them for every place of the picture
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    void room(size_t S) { if (S <= room_) return; x_ = Block<float>(S * D); y_ = Block<float>(S * 2 * FF); a_ = Block<float>(S * D); g_ = Block<float>(S * FF); u_ = Block<uint8_t>(S * FF); s_ = Block<float>(S); room_ = S; }
    void norms(const std::string& p, std::vector<float>& q, std::vector<float>& k) { q = vec(p + "q_norm.weight", HD); k = vec(p + "k_norm.weight", HD); for (auto& v : q) v *= 0.08838834764831845f; }
    void dense(const std::string& n) { const auto d = f_.at(n + ".weight").dims; if (d.size() != 2) throw std::runtime_error(n + " is not a matrix"); auto w = f_.floats(n + ".weight"); used_ += w.size() * 4; dense_[n] = {pack_floats(w.data(), d[0], d[1]), f_.find(n + ".bias") ? vec(n + ".bias", d[0]) : std::vector<float>()}; }
    void run(const std::string& n, const float* x, size_t S, float* out) { const auto& m = dense_.at(n); multiply(t_, m.w, x, S, out, m.b.empty() ? nullptr : m.b.data()); }
    void enter(const float* mul, const float* add, size_t S) { t_.run((S + 15) / 16, [&](size_t j) { alignas(32) float v[D]; for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) { unit(x_ + t * D, mul, add, v, D); s_[t] = to_bytes(v, D, u_ + t * D); } }); }
    void squeeze(const float* x, size_t K, size_t S) { t_.run((S + 15) / 16, [&](size_t j) { alignas(32) float v[FF]; for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) { std::memcpy(v, x + t * K, K * 4); s_[t] = to_bytes(v, K, u_ + t * K); } }); }
    void leave(const float* gate, size_t S) { t_.run((S + 15) / 16, [&](size_t j) { for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) add_times(x_ + t * D, y_ + t * D, gate, D); }); }
    // u_ and s_ hold the input. A LoRA's two matrices are rounded to int8 like the large one, and read the same bytes.
    void matrix(const Bytes& w, const Low& l, size_t S, float* out) { const double t0 = now(); product(t_, w, u_, s_, S, out); const double t1 = now(); spent[0] += t1 - t0; if (!l.a.N) return; const size_t R = l.a.N; if (r_.n < S * R) { r_ = Block<float>(S * R); ru_ = Block<uint8_t>(S * R); rs_ = Block<float>(S); }
        product(t_, l.a, u_, s_, S, r_); t_.run((S + 15) / 16, [&](size_t j) { for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) rs_[t] = to_bytes(r_ + t * R, R, ru_ + t * R, false); }); product(t_, l.b, ru_, rs_, S, out, true); spent[2] += now() - t1; }
    void look(float* y, const std::vector<float>& qw, const std::vector<float>& kw, const std::vector<float>& rope, size_t S, float* out) { const double t0 = now(); if (split_.n < S * 3 * D) split_ = Block<float>(S * 3 * D); float *q = split_, *k = q + S * D, *v = k + S * D;
        t_.run((S + 15) / 16, [&](size_t j) { for (size_t t = j * 16; t < std::min(S, j * 16 + 16); t++) { const float* r = y + t * 3 * D; for (size_t h = 0; h < H; h++) { float *a = q + t * D + h * HD, *b = k + t * D + h * HD; unit(r + h * HD, qw.data(), nullptr, a, HD); unit(r + D + h * HD, kw.data(), nullptr, b, HD); turn(a, &rope[t * HD], &rope[t * HD + 64], 64); turn(b, &rope[t * HD], &rope[t * HD + 64], 64); } std::memcpy(v + t * D, r + 2 * D, D * 4); } });
        attention(t_, q, k, v, S, H, H, HD, false, out); spent[1] += now() - t0; }
    struct Part { std::string name; size_t first, rows; };
    Low low(const std::vector<std::pair<const Lora*, float>>& set, const std::vector<Part>& parts, size_t N, size_t K) {
        size_t r = 0; for (auto& p : parts) for (auto& [lora, s] : set) if (auto* d = lora->find(p.name)) if (s != 0) r += d->rank; if (!r) return {}; const size_t R = (r + 31) / 32 * 32; std::vector<float> a(R * K, 0.0f), b(N * R, 0.0f); size_t at = 0;
        for (auto& p : parts) for (auto& [lora, s] : set) if (auto* d = lora->find(p.name)) if (s != 0) { auto x = lora->down(*d), y = lora->up(*d); const size_t k = size_t(d->rank); if (x.size() != k * K || y.size() != p.rows * k) throw std::runtime_error("the LoRA's " + p.name + " has an unexpected size"); std::copy(x.begin(), x.end(), &a[at * K]); for (size_t n = 0; n < p.rows; n++) for (size_t j = 0; j < k; j++) b[(p.first + n) * R + at + j] = y[n * k + j] * s * d->scale; at += k; }
        // Each pair of a row in one and a column in the other gets the same size, so that the 8 bits serve all of them alike.
        for (size_t j = 0; j < R; j++) { float x = 0, y = 0; for (size_t k = 0; k < K; k++) x = std::max(x, std::fabs(a[j * K + k])); for (size_t n = 0; n < N; n++) y = std::max(y, std::fabs(b[n * R + j])); if (!(x > 0 && y > 0)) continue; const float f = 1 / x; for (size_t k = 0; k < K; k++) a[j * K + k] *= f; for (size_t n = 0; n < N; n++) b[n * R + j] *= x; }
        return {round_bytes(std::move(a), R, K, true), round_bytes(std::move(b), N, R, false)}; }
    static std::vector<float> positions(int h, int w, int text, int rh = 0, int rw = 0, bool alone = false) {  // as engine_moss.hpp's
        const int P = alone ? 0 : h * w, R = rh * rw, S = P + R + text; std::vector<float> r(size_t(S) * HD); double f[16]; for (int b = 0; b < 16; b++) f[b] = std::pow(10000.0, -b / 16.0);
        for (int t = 0; t < S; t++) { double c[4] = {0, 0, 0, 0}; if (t < P) { c[1] = text; c[2] = t / w - (h - 1) / 2.0; c[3] = t % w - (w - 1) / 2.0; } else if (const int k = t - P; k < R) { c[0] = 1; c[1] = text; c[2] = (k / rw + 0.5) * h / rh - h / 2.0; c[3] = (k % rw + 0.5) * w / rw - w / 2.0; } else c[1] = k - R; for (int a = 0; a < 4; a++) for (int b = 0; b < 16; b++) { r[size_t(t) * HD + a * 16 + b] = float(std::cos(c[a] * f[b])); r[size_t(t) * HD + 64 + a * 16 + b] = float(std::sin(c[a] * f[b])); } } return r; }
    int most_; size_t room_ = 0, rows_ = 0; std::vector<float> kept_; std::vector<Layer> layers_; std::vector<Two> blocks_; std::map<std::string, Dense> dense_; std::map<std::string, bool> changed_; std::vector<float> out_norm_; std::vector<std::vector<float>> steps_; Block<float> x_, y_, a_, g_, s_, split_, r_, rs_; Block<uint8_t> u_, ru_;
};

class TextEncoder : public Base {
    static constexpr size_t D = 4096, F = 12288; struct Layer { bool attends; std::vector<float> n1, n2, conv, dt, a, norm, qw, kw; Bytes up, gate, down, q, z, o, k, v; Floats ab; };
public:
    TextEncoder(Threads& t, const std::string& path) : Base(t, path) {
        for (const char* p : {"model.language_model.", "language_model.model.", "model."}) { f_.prefix = p; if (f_.find("embed_tokens.weight")) break; }
        if (!f_.find("layers.31.mlp.up_proj.weight") || f_.at("embed_tokens.weight").dims != std::vector<uint64_t>{248320, D}) throw std::runtime_error(path + " is not Qwen3.5-9B in int8");
        for (int i = 0; i < 32; i++) { const std::string p = "layers." + std::to_string(i) + "."; Layer l{}; l.attends = i % 4 == 3; l.n1 = norm(p + "input_layernorm.weight", D); l.n2 = norm(p + "post_attention_layernorm.weight", D); l.up = bytes(p + "mlp.up_proj", F, D); l.gate = bytes(p + "mlp.gate_proj", F, D); l.down = bytes(p + "mlp.down_proj", D, F);
            if (l.attends) { const std::string s = p + "self_attn."; l.q = bytes(s + "q_proj", 8192, D); l.k = bytes(s + "k_proj", 1024, D); l.v = bytes(s + "v_proj", 1024, D); l.o = bytes(s + "o_proj", D, D); l.qw = norm(s + "q_norm.weight", 256); for (auto& x : l.qw) x /= 16; l.kw = norm(s + "k_norm.weight", 256); }
            else { const std::string s = p + "linear_attn."; l.q = bytes(s + "in_proj_qkv", 8192, D); l.z = bytes(s + "in_proj_z", D, D); l.o = bytes(s + "out_proj", D, D); auto w = vec(s + "in_proj_b.weight", 32 * D), wa = vec(s + "in_proj_a.weight", 32 * D); w.insert(w.end(), wa.begin(), wa.end()); l.ab = pack_floats(w.data(), 64, D); l.conv = vec(s + "conv1d.weight", 8192 * 4); l.dt = vec(s + "dt_bias", 32); l.a = vec(s + "A_log", 32); for (auto& x : l.a) x = std::exp(x); l.norm = vec(s + "norm.weight", 128); }
            layers_.push_back(std::move(l)); }
        last_ = norm("norm.weight", D); scales_ = vec("embed_tokens.weight_scale", 248320);
    }
    std::vector<float> run(const std::vector<int>& ids) {
        const size_t S = ids.size(); if (S < 1 || S > 4096) throw std::runtime_error("a prompt may have 1 to 4096 tokens"); std::vector<float> x(S * D); Block<float> y(S * F), g(S * F), h(S * D), n(S * D), s(S), ab(S * 64), c(S * 8192); Block<uint8_t> u(S * F);
        for (size_t t = 0; t < S; t++) { if (ids[t] < 0 || ids[t] >= 248320) throw std::runtime_error("a token beyond the vocabulary"); int8_t row[D]; f_.read(f_.at("embed_tokens.weight"), row, size_t(ids[t]) * D, D); for (size_t k = 0; k < D; k++) x[t * D + k] = float(row[k]) * scales_[ids[t]]; rotate(&x[t * D], D); }
        std::vector<float> rope(S * 64); for (size_t t = 0; t < S; t++) for (int i = 0; i < 32; i++) { const double a = double(t) * std::pow(1e7, -i / 32.0); rope[t * 64 + i] = float(std::cos(a)); rope[t * 64 + 32 + i] = float(std::sin(a)); }
        auto squeeze = [&](const float* v, size_t K) { t_.run(S, [&, v, K](size_t t) { alignas(32) float w[F]; std::memcpy(w, v + t * K, K * 4); s[t] = to_bytes(w, K, u + t * K); }); }; auto add = [&](const float* v) { t_.run(S, [&, v](size_t t) { for (size_t k = 0; k < D; k++) x[t * D + k] += v[t * D + k]; }); }; auto into = [&](const std::vector<float>& w) { t_.run(S, [&](size_t t) { unit(&x[t * D], w.data(), nullptr, n + t * D, D); }); squeeze(n, D); };
        for (auto& l : layers_) { into(l.n1); product(t_, l.q, u, s, S, y);
            if (l.attends) { product(t_, l.k, u, s, S, g); product(t_, l.v, u, s, S, g + S * 1024);
                t_.run(S, [&](size_t t) { for (size_t i = 0; i < 16; i++) { float* q = c + (t * 16 + i) * 256; unit(y + (t * 16 + i) * 512, l.qw.data(), nullptr, q, 256); turn(q, &rope[t * 64], &rope[t * 64 + 32], 32); sigmoid(y + (t * 16 + i) * 512 + 256, 256); } for (size_t i = 0; i < 4; i++) { float* k = g + (t * 4 + i) * 256; unit(k, l.kw.data(), nullptr, k, 256); turn(k, &rope[t * 64], &rope[t * 64 + 32], 32); } });
                attention(t_, c, g, g + S * 1024, S, 16, 4, 256, true, h); t_.run(S, [&](size_t t) { for (size_t i = 0; i < 16; i++) moss::cpu::times(h + (t * 16 + i) * 256, y + (t * 16 + i) * 512 + 256, 256); }); }
            else { product(t_, l.z, u, s, S, g); multiply(t_, l.ab, n, S, ab);
                t_.run(S, [&](size_t t) { float* o = c + t * 8192; for (size_t k = 0; k < 8192; k++) { float v = 0; for (size_t j = t < 3 ? 3 - t : 0; j < 4; j++) v += y[(t + j - 3) * 8192 + k] * l.conv[k * 4 + j]; o[k] = v; } silu(o, 8192); for (size_t i = 0; i < 32; i++) { float *p = o + i * 128, r = 1 / std::sqrt(dot(p, p, 128) + 1e-6f); for (int k = 0; k < 128; k++) p[k] *= r; } silu(g + t * D, D); });
                t_.run(32, [&](size_t i) { alignas(32) float st[128][128] = {}; for (size_t t = 0; t < S; t++) { const float *q = c + t * 8192 + i / 2 * 128, *k = q + 2048, *v = c + t * 8192 + 4096 + i * 128, *p = ab + t * 64; float* o = h + (t * 32 + i) * 128; const float beta = 1 / (1 + std::exp(-p[i])), decay = std::exp(-l.a[i] * std::log1p(std::exp(p[32 + i] + l.dt[i])));
                    // Row r of the state belongs to value r. Its reading and its change use the state after the decay.
                    for (int r = 0; r < 128; r++) { const float was = dot(st[r], k, 128) * decay; scale_add(st[r], decay, k, (v[r] - was) * beta, 128); o[r] = dot(st[r], q, 128) * 0.08838834764831845f; } unit(o, l.norm.data(), nullptr, o, 128); moss::cpu::times(o, g + (t * 32 + i) * 128, 128); } }); }
            squeeze(h, D); product(t_, l.o, u, s, S, y); add(y); into(l.n2); product(t_, l.up, u, s, S, y); product(t_, l.gate, u, s, S, g); t_.run(S, [&](size_t t) { silu(g + t * F, F); moss::cpu::times(y + t * F, g + t * F, F); }); squeeze(y, F); product(t_, l.down, u, s, S, g); add(g); }
        for (size_t t = 0; t < S; t++) unit(&x[t * D], last_.data(), nullptr, &x[t * D], D); return x;
    }
private:
    std::vector<float> norm(const std::string& n, size_t size) const { auto v = vec(n, size); for (auto& x : v) x += 1.0f; return v; }  // the file stores these as their distance from 1
    std::vector<Layer> layers_; std::vector<float> last_, scales_;
};

// What the image encoder and decoder share, as in vae_flux2.hpp.
class Coder : public Base {
protected:
    struct Conv { Floats w; std::vector<float> b; size_t side; }; struct Picture { Block<float> p; size_t c, h, w; size_t row() const { return (w + 2) * c; } float* at(size_t y, size_t x) const { return p + (y + 1) * row() + (x + 1) * c; } };  // with a border of one empty point
    Coder(Threads& t, const std::string& path, const std::string& side) : Base(t, path), side_(side) { flux_names(f_); if (!f_.find(side + ".conv_in.weight")) throw std::runtime_error(path + " has no image " + side); mean_ = vec("bn.running_mean", 128); dev_ = vec("bn.running_var", 128); for (auto& v : dev_) v = std::sqrt(v + 1e-4f); for (auto& [n, d] : f_.tensors) if (n.rfind(side + ".", 0) == 0 && n.size() > 7 && n.compare(n.size() - 7, 7, ".weight") == 0) { const std::string b = n.substr(0, n.size() - 7); if (d.dims.size() == 4) conv_[b] = conv(b); else norm_[b] = {f_.floats(n), f_.floats(b + ".bias")}; } }
    Conv conv(const std::string& n) { const auto d = f_.at(n + ".weight").dims; const size_t S = d[2], O = (d[0] + 15) / 16 * 16, C = d[1]; if (d[3] != S || (S != 1 && S != 3)) throw std::runtime_error(n + " has an unexpected size"); auto w = f_.floats(n + ".weight"), b = f_.floats(n + ".bias"); b.resize(O, 0.0f); std::vector<float> o(O * C * S * S, 0.0f); for (size_t r = 0; r < d[0]; r++) for (size_t c = 0; c < C; c++) for (size_t s = 0; s < S * S; s++) o[r * C * S * S + s * C + c] = w[(r * C + c) * S * S + s]; used_ += o.size() * 4; return {pack_floats(o.data(), O, C * S * S), b, S}; }
    Picture picture(size_t c, size_t h, size_t w) { Picture p{Block<float>(c * (h + 2) * (w + 2)), c, h, w}; t_.run(h + 2, [&](size_t y) { float* r = p.p + y * p.row(); if (y == 0 || y == h + 1) std::memset(r, 0, p.row() * 4); else { std::memset(r, 0, c * 4); std::memset(r + (w + 1) * c, 0, c * 4); } }); return p; }
    Picture turned(const std::string& n, const Picture& x, Picture* onto = nullptr) {
        const Conv& f = conv_.at(n); const size_t K = f.w.K, O = f.w.N, C = x.c, T = 24; if (K != C * f.side * f.side) throw std::runtime_error(n + " does not fit"); Picture made{Block<float>(), O, x.h, x.w}; if (!onto) made = picture(O, x.h, x.w); const Picture& y = onto ? *onto : made; const size_t parts = (x.w + T - 1) / T;
        t_.run(x.h * parts, [&](size_t j) { const size_t r = j / parts, a = j % parts * T, k = std::min(T, x.w - a); static thread_local std::vector<float> in; in.resize(T * K); const float* from = x.at(r, a); if (f.side == 3) { for (size_t i = 0; i < k; i++) for (size_t s = 0; s < 3; s++) std::memcpy(&in[i * K + s * 3 * C], x.p + (r + s) * x.row() + (a + i) * C, 3 * C * 4); from = in.data(); }
            float* to = y.at(r, a); multiply(k, K, from, K, f.w.w.data(), O, to, O, onto != nullptr); for (size_t i = 0; i < k; i++) for (size_t c = 0; c < O; c++) to[i * O + c] += f.b[c]; });
        return made; }
    void curve(const std::string& n, Picture& x, bool bend) {  // 32 groups of channels to mean 0 and variance 1, then SiLU, in place
        const auto& [w, b] = norm_.at(n); const size_t G = x.c / 32; std::vector<double> s(x.h * 64, 0.0); t_.run(x.h, [&](size_t y) { double* o = &s[y * 64]; std::vector<float> a(x.c, 0.0f), q(x.c, 0.0f); for (size_t k = 0; k < x.w; k++) { const float* p = x.at(y, k); for (size_t c = 0; c < x.c; c++) { a[c] += p[c]; q[c] += p[c] * p[c]; } } for (size_t c = 0; c < x.c; c++) { o[c / G] += a[c]; o[32 + c / G] += q[c]; } });
        std::vector<float> mul(x.c), add(x.c); const double count = double(G) * x.h * x.w; for (size_t g = 0; g < 32; g++) { double m = 0, v = 0; for (size_t y = 0; y < x.h; y++) { m += s[y * 64 + g]; v += s[y * 64 + 32 + g]; } m /= count; v = v / count - m * m; const double r = 1 / std::sqrt(std::max(v, 0.0) + 1e-6); for (size_t c = g * G; c < (g + 1) * G; c++) { mul[c] = float(r * w[c]); add[c] = float(b[c] - m * r * w[c]); } }
        t_.run(x.h, [&](size_t y) { for (size_t k = 0; k < x.w; k++) { float* p = x.at(y, k); for (size_t c = 0; c < x.c; c++) p[c] = p[c] * mul[c] + add[c]; } if (bend) silu(x.at(y, 0), x.w * x.c); }); }
    Picture copy(const Picture& x) { Picture y{Block<float>(x.p.n), x.c, x.h, x.w}; t_.run(x.h + 2, [&](size_t r) { std::memcpy(y.p + r * x.row(), x.p + r * x.row(), x.row() * 4); }); return y; }
    Picture block(const std::string& n, Picture x) { Picture y = conv_.count(n + ".nin_shortcut") ? turned(n + ".nin_shortcut", x) : copy(x); curve(n + ".norm1", x, true); { Picture h = turned(n + ".conv1", x); x = std::move(h); } curve(n + ".norm2", x, true); turned(n + ".conv2", x, &y); return y; }
    void middle(Picture& x) { const std::string a = side_ + ".mid.attn_1."; const size_t P = x.h * x.w, C = x.c; Picture n = copy(x); curve(a + "norm", n, false); Block<float> v[3]; const char* names[] = {"q", "k", "v"}; for (int i = 0; i < 3; i++) { const Picture y = turned(a + names[i], n); v[i] = Block<float>(P * C); t_.run(x.h, [&](size_t r) { std::memcpy(v[i] + r * x.w * C, y.at(r, 0), x.w * C * 4); }); }
        const float f = float(1 / std::sqrt(double(C))); for (size_t i = 0; i < P * C; i++) v[0][i] *= f; Block<float> o(P * C); attention(t_, v[0], v[1], v[2], P, 1, 1, C, false, o); t_.run(x.h, [&](size_t r) { std::memcpy(n.at(r, 0), o + r * x.w * C, x.w * C * 4); }); turned(a + "proj_out", n, &x); }
    std::string side_; std::vector<float> mean_, dev_; std::map<std::string, Conv> conv_; std::map<std::string, std::pair<std::vector<float>, std::vector<float>>> norm_;
};

class Decoder : public Coder {
public:
    Decoder(Threads& t, const std::string& path) : Coder(t, path, "decoder") {}
    std::vector<uint8_t> decode(const float* latent, int h, int w) {
        const size_t H = size_t(h) * 2, W = size_t(w) * 2; Picture z = picture(32, H, W); for (size_t y = 0; y < H; y++) for (size_t x = 0; x < W; x++) for (size_t c = 0; c < 32; c++) { const size_t j = c * 4 + y % 2 * 2 + x % 2; z.at(y, x)[c] = latent[(j * h + y / 2) * w + x / 2] * dev_[j] + mean_[j]; }
        Picture x = turned("decoder.post_quant_conv", z); x = turned("decoder.conv_in", x); x = block("decoder.mid.block_1", std::move(x)); middle(x); x = block("decoder.mid.block_2", std::move(x));
        for (int l = 3; l >= 0; l--) { const std::string u = "decoder.up." + std::to_string(l) + "."; for (int i = 0; i < 3; i++) x = block(u + "block." + std::to_string(i), std::move(x)); if (l) { Picture b = picture(x.c, x.h * 2, x.w * 2); t_.run(b.h, [&](size_t y) { for (size_t k = 0; k < b.w; k++) std::memcpy(b.at(y, k), x.at(y / 2, k / 2), x.c * 4); }); x = Picture{Block<float>(), 0, 0, 0}; x = turned(u + "upsample.conv", b); } }
        curve("decoder.norm_out", x, true); const Picture o = turned("decoder.conv_out", x); std::vector<uint8_t> rgb(o.h * o.w * 3);
        for (size_t y = 0; y < o.h; y++) for (size_t k = 0; k < o.w; k++) for (int c = 0; c < 3; c++) rgb[(y * o.w + k) * 3 + c] = uint8_t(std::lround(std::clamp((o.at(y, k)[c] * 0.5f + 0.5f) * 255.0f, 0.0f, 255.0f))); return rgb;
    }
};

class Encoder : public Coder {
public:
    Encoder(Threads& t, const std::string& path) : Coder(t, path, "encoder") {}
    std::vector<float> encode(const uint8_t* rgb, int h, int w) {
        const size_t H = size_t(h) * 16, W = size_t(w) * 16; Picture x = picture(3, H, W); for (size_t y = 0; y < H; y++) for (size_t k = 0; k < W * 3; k++) x.at(y, 0)[k] = rgb[y * W * 3 + k] / 127.5f - 1.0f; x = turned("encoder.conv_in", x);
        for (int l = 0; l < 4; l++) { const std::string d = "encoder.down." + std::to_string(l) + "."; for (int i = 0; i < 2; i++) x = block(d + "block." + std::to_string(i), std::move(x)); if (l < 3) x = halved(d + "downsample.conv", x); }
        x = block("encoder.mid.block_1", std::move(x)); middle(x); x = block("encoder.mid.block_2", std::move(x)); curve("encoder.norm_out", x, true); const Picture o = turned("encoder.quant_conv", turned("encoder.conv_out", x)); std::vector<float> latent(size_t(128) * h * w);
        for (size_t y = 0; y < o.h; y++) for (size_t k = 0; k < o.w; k++) for (size_t c = 0; c < 32; c++) { const size_t j = c * 4 + y % 2 * 2 + k % 2; latent[(j * h + y / 2) * w + k / 2] = (o.at(y, k)[c] - mean_[j]) / dev_[j]; } return latent;
    }
private:
    // A convolution in steps of 2 with zeros on the right and below: the ordinary one, of which every second pixel stays.
    Picture halved(const std::string& n, const Picture& x) { const Picture b = turned(n, x); Picture y = picture(x.c, x.h / 2, x.w / 2); t_.run(y.h, [&](size_t r) { for (size_t k = 0; k < y.w; k++) std::memcpy(y.at(r, k), b.at(r * 2 + 1, k * 2 + 1), x.c * 4); }); return y; }
};
} // namespace b4a::moss::cpu
