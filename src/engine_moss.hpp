// MOSS-Image's transformer from its int8 .safetensors file: noise and a prompt's rows in, the direction to move the picture out.
// The prompt passes two blocks of its own once per picture; the 42 large blocks run for every step. The steps' shifts and scales come from one matrix that all
// blocks share, so they are worked out for all steps before the first.
#pragma once
#include <algorithm>
#include <memory>
#include "kernels_moss.hpp"
#include "lora_moss.hpp"
#include "blend_moss.hpp"

namespace b4a::moss {
constexpr int LAYERS = 42, LATENT = 128, TEXT = 4096;

// Video memory in blocks of at most 1 GiB. Freed with the object.
class Memory {
public:
    explicit Memory(sycl::queue& q) : q_(q) {}
    ~Memory() { for (auto* p : all_) sycl::free(p, q_); }
    Memory(const Memory&) = delete; Memory& operator=(const Memory&) = delete;
    template <class T> T* dev(size_t n) { const size_t b = (n * sizeof(T) + 255) & ~size_t(255); if (b > (size_t(1) << 30)) throw std::runtime_error("one block of video memory may not pass 1 GiB");
        T* p = static_cast<T*>(sycl::aligned_alloc_device(256, b, q_)); if (!p) throw std::runtime_error("out of video memory"); all_.push_back(p); used += b; return p; }
    template <class T, class V> T* put(const std::vector<V>& v) { static_assert(sizeof(T) == sizeof(V)); T* p = dev<T>(v.size()); q_.memcpy(p, v.data(), v.size() * sizeof(V)).wait_and_throw(); return p; }
    size_t used = 0;
private:
    sycl::queue& q_; std::vector<void*> all_;
};

// A prompt after its own two blocks, with the positions of a picture of h x w tokens beside it.
struct Prompt { int n = 0, padded = 0, h = 0, w = 0, rh = 0, rw = 0; std::unique_ptr<Memory> mem; float *rows = nullptr, *rope = nullptr; };

class Engine {
protected:
    struct Int8 { int8_t* w; float* s; }; struct Fp16 { half* w; float* b; };
    struct Low { half *a = nullptr, *b = nullptr; int rank = 0; };
    struct Layer { Int8 qkv, o, up, down; Low lqkv, lo, lup, ldown; float *qw, *kw; std::vector<float> n1, n2; bool bound; };
    struct Block { Fp16 qkv, proj, up, down; float *n1, *n2, *qw, *kw; bool bound; };
public:
    // second, share: another file to blend in (blend_moss.hpp).
    Engine(sycl::queue q, const std::string& path, int most_tokens, const std::string& second = "", float share = 0) : q_(std::move(q)), mem_(q_), f_(path, second, share), most_(pad(most_tokens)) {
        if (!moss_names(f_)) throw std::runtime_error(path + " is not a MOSS-Image model with joined int8 matrices");
        for (int i = 0; i < LAYERS; i++) { const std::string p = "layers." + std::to_string(i) + "."; Layer l; l.qkv = int8(p + "proj.qkv", 3 * DIM, DIM); l.o = int8(p + "proj.o", DIM, DIM); l.up = int8(p + "proj.ffn_up_gate", 2 * FF, DIM, true); l.down = int8(p + "proj.ffn_down", DIM, FF);
            l.n1 = vec(p + "norm1.weight", DIM); l.n2 = vec(p + "norm2.weight", DIM); l.bound = norms(p, l.qw, l.kw); layers_.push_back(std::move(l)); }
        for (int i = 0; i < 2; i++) { const std::string p = "text_embedder.blocks." + std::to_string(i) + "."; Block b; b.qkv = fp16(p + "qkv", 3 * DIM, DIM); b.proj = fp16(p + "proj", DIM, DIM); b.down = fp16(p + "ffn_down", DIM, FF);
            // One matrix for both halves of the gated layer, the hidden rows first.
            auto w = f_.floats(p + "ffn_up.weight"), g = f_.floats(p + "ffn_gate.weight"), wb = vec(p + "ffn_up.bias", FF), gb = vec(p + "ffn_gate.bias", FF); w.insert(w.end(), g.begin(), g.end()); wb.insert(wb.end(), gb.begin(), gb.end()); if (w.size() != size_t(2 * FF) * DIM) throw std::runtime_error(p + "ffn_up has an unexpected size");
            std::vector<float> bias(2 * FF); for (size_t r = 0; r < bias.size(); r++) bias[r] = wb[source_row(r, 2 * FF, true)]; b.up = {mem_.put<half>(pack_half(w.data(), 2 * FF, DIM, true)), mem_.put<float>(bias)}; floats_[p + "up"] = {b.up.w, 2 * FF, DIM, true, {{p + "ffn_up", 0, FF}, {p + "ffn_gate", FF, FF}}};
            b.n1 = mem_.put<float>(vec(p + "norm1.weight", DIM)); b.n2 = mem_.put<float>(vec(p + "norm2.weight", DIM)); b.bound = norms(p, b.qw, b.kw); blocks_.push_back(b); }
        text_in_ = fp16("text_embedder.proj", DIM, TEXT); picture_in_ = fp16("video_embedder", DIM, LATENT); picture_out_ = fp16("final_linear_video", LATENT, DIM, false); out_norm_ = vec("final_norm_video.weight", DIM);
        time0_ = fp16("time_embedding.0", DIM, 256); time2_ = fp16("time_embedding.2", DIM, DIM); shared_ = fp16("shared_block_modulation", 6 * DIM, DIM); head_ = fp16("video_head_modulation", 2 * DIM, DIM);
        const size_t S = size_t(most_); x_ = mem_.dev<float>(S * DIM); y_ = mem_.dev<half>(S * 3 * DIM); bytes_ = mem_.dev<int8_t>(S * FF); scale_ = mem_.dev<float>(S); qs_ = mem_.dev<half>(S * DIM); ks_ = mem_.dev<half>(S * DIM); a_ = mem_.dev<half>(S * DIM); vs_ = mem_.dev<bf16>(S * DIM); if (!XMX) room_ = mem_.dev<half>(attention_room(most_));
        turn_ = mem_.dev<float>(TURN); plain_ = mem_.dev<half>(S * DIM); latent_ = mem_.dev<float>(S * LATENT);
        q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used; }
    int most() const { return most_; }

    // LoRAs with their strengths, in place of those set before. The int8 matrices stay as they are: a LoRA's two small matrices run beside them. The few
    // matrices outside the 42 blocks are small, so there the change is added to the weights. Prompts made before must be made again if that returns true.
    bool loras(const std::vector<std::pair<const Lora*, float>>& set) {
        q_.wait_and_throw(); low_.reset(); auto fresh = std::make_unique<Memory>(q_); int most = 0;
        for (int i = 0; i < LAYERS; i++) { const std::string p = "layers." + std::to_string(i) + ".proj."; auto& l = layers_[i];
            l.lqkv = low(*fresh, set, {{p + "qkv", 0, 3 * DIM}, {p + "q", 0, DIM}, {p + "k", DIM, DIM}, {p + "v", 2 * DIM, DIM}}, 3 * DIM, DIM, false); l.lo = low(*fresh, set, {{p + "o", 0, DIM}}, DIM, DIM, false); l.lup = low(*fresh, set, {{p + "ffn_up_gate", 0, 2 * FF}}, 2 * FF, DIM, true); l.ldown = low(*fresh, set, {{p + "ffn_down", 0, DIM}}, DIM, FF, false);
            most = std::max({most, l.lqkv.rank, l.lo.rank, l.lup.rank, l.ldown.rank}); }
        if (most) lx_ = fresh->dev<half>(size_t(most_) * most); bool text = false;
        const Lora* own = nullptr; for (auto& [lora, s] : set) if (s != 0 && lora->wide()) own = lora; guide_in_ = {};
        for (auto& [name, m] : floats_) { std::vector<float> w; if (own && name == "video_embedder") { w = way_in(*own, *fresh, whole(m)); m.now = true; } for (auto& part : m.parts) { bool any = false; for (auto& [lora, strength] : set) any |= strength != 0 && lora->find(part.name); if (!any && !m.changed) continue; if (w.empty()) w = whole(m); for (auto& [lora, strength] : set) if (auto* d = lora->find(part.name)) lora->add(*d, strength, &w[size_t(part.first) * m.K], part.rows, m.K); m.now |= any; }
            if (!w.empty()) { auto h = pack_half(w.data(), m.N, m.K, m.pairs); q_.memcpy(m.w, h.data(), h.size() * 2).wait_and_throw(); if (name.rfind("text_", 0) == 0) text = true; } if (name == "video_embedder" && (m.changed || m.now)) { const auto b = own ? own->way_in_bias() : vec(name + ".bias", DIM); q_.memcpy(picture_in_.b, b.data(), b.size() * 4).wait_and_throw(); } m.changed = m.now; m.now = false; }
        low_ = std::move(fresh); steps_.clear(); return text;
    }
    // rows: the text encoder's output, [n][4096]. rh, rw: the size of the reference() that the steps will look at, if there is one.
    Prompt prompt(const float* rows, int n, int h, int w, int rh = 0, int rw = 0) {
        const int T = pad(n), P = h * w + rh * rw; if (n < 1 || h < 1 || w < 1 || pad(P + n) > most_) throw std::runtime_error("the picture and its prompt take " + std::to_string(P + n) + " tokens, more than the " + std::to_string(most_) + " there is room for");
        Prompt p; p.n = n; p.padded = T; p.h = h; p.w = w; p.rh = rh; p.rw = rw; p.mem = std::make_unique<Memory>(q_); p.rows = p.mem->dev<float>(size_t(T) * DIM); p.rope = p.mem->put<float>(positions(h, w, n, pad(P + n), rh, rw));
        std::vector<sycl::half> in(size_t(T) * TEXT, sycl::half(0.0f)); for (size_t i = 0; i < size_t(n) * TEXT; i++) in[i] = rows[i]; q_.memcpy(y_, in.data(), in.size() * 2).wait_and_throw();
        dense<Out::Float>(q_, text_in_.w, text_in_.b, y_, TEXT, DIM, T, p.rows); float* rope = p.mem->put<float>(positions(0, 0, n, T));
        for (auto& b : blocks_) {
            to_half<true>(q_, p.rows, b.n1, nullptr, DIM, T, a_); dense<Out::Half>(q_, b.qkv.w, b.qkv.b, a_, DIM, 3 * DIM, T, y_); heads(q_, y_, b.qw, b.kw, rope, T, qs_, ks_, vs_); attend(b.bound, n, T); dense<Out::Add>(q_, b.proj.w, b.proj.b, a_, DIM, DIM, T, p.rows);
            to_half<true>(q_, p.rows, b.n2, nullptr, DIM, T, a_); dense<Out::Situ>(q_, b.up.w, b.up.b, a_, DIM, 2 * FF, T, y_); dense<Out::Add>(q_, b.down.w, b.down.b, y_, FF, DIM, T, p.rows); }
        q_.wait_and_throw(); return p;
    }
    // The shifts and scales for the times (0 .. 1) of all steps to come.
    void times(const std::vector<float>& t) {
        steps_.assign(t.size(), {});
        for (size_t first = 0; first < t.size(); first += 16) {
            std::vector<sycl::half> in(16 * 256, sycl::half(0.0f)); const size_t k = std::min<size_t>(16, t.size() - first);
            for (size_t i = 0; i < k; i++) for (int j = 0; j < 128; j++) { const double a = double(t[first + i]) * 1000.0 * std::pow(10000.0, -j / 128.0); in[i * 256 + j] = float(std::cos(a)); in[i * 256 + 128 + j] = float(std::sin(a)); }
            std::vector<float> v(16 * DIM); q_.memcpy(a_, in.data(), in.size() * 2); dense<Out::Float>(q_, time0_.w, time0_.b, a_, 256, DIM, 16, turn_); q_.memcpy(v.data(), turn_, v.size() * 4).wait_and_throw();
            std::vector<sycl::half> s(v.size()); for (size_t i = 0; i < v.size(); i++) s[i] = v[i] / (1.0f + std::exp(-v[i])); q_.memcpy(a_, s.data(), s.size() * 2);
            dense<Out::Half>(q_, time2_.w, time2_.b, a_, DIM, DIM, 16, y_); std::vector<float> m(16 * 6 * DIM), h(16 * 2 * DIM);
            dense<Out::Float>(q_, shared_.w, shared_.b, y_, DIM, 6 * DIM, 16, turn_); q_.memcpy(m.data(), turn_, m.size() * 4).wait_and_throw(); dense<Out::Float>(q_, head_.w, head_.b, y_, DIM, 2 * DIM, 16, turn_); q_.memcpy(h.data(), turn_, h.size() * 4).wait_and_throw();
            for (size_t i = 0; i < k; i++) { auto& o = steps_[first + i]; o.assign(&m[i * 6 * DIM], &m[i * 6 * DIM] + 6 * DIM); o.insert(o.end(), &h[i * 2 * DIM], &h[i * 2 * DIM] + 2 * DIM); }
        }
    }
    // A small picture, [128][rh][rw], that the steps of a picture of h x w look at while they fill its marked places, as AnyPaint does it: it passes the layers once,
    // on its own and as if it were finished (which: the step with time 0). Its rows before each attention are kept in system RAM and join the picture's in every step.
    void reference(const float* latent, int rh, int rw, int h, int w, size_t which) {
        const int R = rh * rw, S = pad(R); if (R < 16 || R % 16 || S > most_) throw std::runtime_error("the reference picture has no fitting size"); const size_t D = DIM, L = size_t(R) * 3 * D;
        if (kept_ && held_ < L * LAYERS) { sycl::free(kept_, q_); kept_ = nullptr; } if (!kept_) { kept_ = sycl::malloc_host<half>(L * LAYERS, q_); held_ = L * LAYERS; if (!kept_) throw std::runtime_error("out of system RAM"); }
        Memory m(q_); const float* rope = m.put<float>(positions(h, w, 0, S, rh, rw, true)); shifts(which); begin(latent, R, S); layers(rope, R, S, [&](int i) { q_.memcpy(kept_ + size_t(i) * L, y_, L * 2); }); q_.wait_and_throw(); rows_ = R;
    }
    // The color map and the depth map as latents, [256][h][w], for the steps that are guided; nullptr: none. Needs a control file among the loras().
    void guide(const float* maps, int P) {
        q_.wait_and_throw(); guide_.reset(); if (!maps) return; if (!guide_in_.w) throw std::runtime_error("the control file for color and depth is not in use");
        const size_t Q = size_t(P + 15) / 16 * 16; std::vector<sycl::half> in(Q * 2 * LATENT, sycl::half(0.0f)); for (size_t t = 0; t < size_t(P); t++) for (size_t k = 0; k < 2 * LATENT; k++) in[t * 2 * LATENT + k] = maps[k * P + t];
        guide_ = std::make_unique<Memory>(q_); maps_ = guide_->dev<half>(in.size()); q_.memcpy(maps_, in.data(), in.size() * 2).wait_and_throw();
    }
    // latent, out: [128][h][w].
    void step(const float* latent, const Prompt& p, size_t which, float* out, bool guided = false) {
        const int P = p.h * p.w, R = p.rh * p.rw, n = P + R + p.n, S = pad(n); const size_t D = DIM, L = size_t(R) * 3 * D; if (R && R != rows_) throw std::runtime_error("the reference picture is missing"); shifts(which);
        const int Q = begin(latent, P, S); if (guided) dense<Out::Add>(q_, guide_in_.w, nullptr, maps_, 2 * LATENT, DIM, Q, x_); q_.memcpy(x_ + size_t(P + R) * D, p.rows, size_t(p.n) * D * 4);
        layers(p.rope, n, S, [&](int i) { if (R) q_.memcpy(y_ + size_t(P) * 3 * D, kept_ + size_t(i) * L, L * 2); }); const float* gf = turn_ + size_t(LAYERS) * 2 * D + 3 * D;
        to_half<true>(q_, x_, gf + D, gf + 2 * D, DIM, Q, a_); dense<Out::Float>(q_, picture_out_.w, nullptr, a_, DIM, LATENT, Q, latent_);
        std::vector<float> o(size_t(Q) * LATENT); q_.memcpy(o.data(), latent_, o.size() * 4).wait_and_throw(); q_.throw_asynchronous();
        for (int t = 0; t < P; t++) for (int k = 0; k < LATENT; k++) out[size_t(k) * P + t] = o[size_t(t) * LATENT + k];
    }
    ~Engine() { if (kept_) { q_.wait(); sycl::free(kept_, q_); } }
    Engine(const Engine&) = delete; Engine& operator=(const Engine&) = delete;
protected:  // Trainer (train_moss.hpp) goes the same way back
    // The factors and shifts of one step go to the card.
    void shifts(size_t which) {
        const size_t D = DIM; const auto& m = steps_.at(which);
        std::vector<float> c(TURN); float* c0 = c.data();  // [layer][4][DIM] of factors and shifts, then the two gates, then the way out
        for (int i = 0; i < LAYERS; i++) for (size_t k = 0; k < D; k++) { float* o = c0 + size_t(i) * 2 * D; o[k] = layers_[i].n1[k] * (1 + m[D + k]); o[D + k] = layers_[i].n2[k] * (1 + m[4 * D + k]); }
        const size_t R = size_t(LAYERS) * 2 * D; std::copy_n(&m[0], D, c0 + R); std::copy_n(&m[3 * D], D, c0 + R + D); std::copy_n(&m[2 * D], D, c0 + R + 2 * D); std::copy_n(&m[5 * D], D, c0 + R + 3 * D);
        for (size_t k = 0; k < D; k++) { c0[R + 4 * D + k] = out_norm_[k] * (1 + m[7 * D + k]); c0[R + 5 * D + k] = m[6 * D + k]; }
        q_.memcpy(turn_, c0, (R + 6 * D) * 4).wait_and_throw();
    }
    // A picture's tokens become the first rows of S, the rest is empty.
    int begin(const float* latent, int P, int S) {
        const size_t D = DIM; const int Q = (P + 15) / 16 * 16; std::vector<sycl::half> in(size_t(Q) * LATENT, sycl::half(0.0f)); for (int t = 0; t < P; t++) for (int k = 0; k < LATENT; k++) in[size_t(t) * LATENT + k] = latent[size_t(k) * P + t];
        q_.memcpy(a_, in.data(), in.size() * 2).wait_and_throw(); q_.fill(x_, 0.0f, size_t(S) * D);
        dense<Out::Float>(q_, picture_in_.w, picture_in_.b, a_, LATENT, DIM, Q, x_); return Q;
    }
    // All layers for S rows, of which n count. between(i) may read or change the rows y_ of layer i before its attention.
    template <class F> void layers(const float* rope, int n, int S, const F& between) {
        const size_t D = DIM; const float *sa = turn_ + size_t(LAYERS) * 2 * D, *sf = sa + D, *ga = sf + D, *gf = ga + D;
        for (int i = 0; i < LAYERS; i++) { auto& l = layers_[i]; const float *ma = turn_ + size_t(i) * 2 * D, *mf = ma + D;
            quantize<DIM, true, float>(q_, x_, ma, sa, S, bytes_, scale_); if (l.lqkv.rank) to_half<true>(q_, x_, ma, sa, DIM, S, plain_); mat<DIM, Tail::Store>(l.qkv, l.lqkv, plain_, 3 * DIM, S, y_); between(i); heads(q_, y_, l.qw, l.kw, rope, S, qs_, ks_, vs_); attend(l.bound, n, S);
            quantize<DIM, false, half>(q_, a_, nullptr, nullptr, S, bytes_, scale_); mat<DIM, Tail::Add>(l.o, l.lo, a_, DIM, S, x_, ga);
            quantize<DIM, true, float>(q_, x_, mf, sf, S, bytes_, scale_); if (l.lup.rank) to_half<true>(q_, x_, mf, sf, DIM, S, plain_); mat<DIM, Tail::Situ>(l.up, l.lup, plain_, 2 * FF, S, y_);
            quantize<FF, false, half>(q_, y_, nullptr, nullptr, S, bytes_, scale_); mat<FF, Tail::Add>(l.down, l.ldown, y_, DIM, S, x_, gf); }
    }
    static constexpr size_t TURN = std::max<size_t>(size_t(LAYERS) * 2 * DIM + 6 * DIM, 16 * 6 * DIM);
    static int pad(int n) { return (n + PAD - 1) / PAD * PAD; }
    std::vector<float> vec(const std::string& n, size_t size) const { auto v = f_.floats(n); if (v.size() != size) throw std::runtime_error(n + " has an unexpected size"); return v; }
    Int8 int8(const std::string& n, size_t N, size_t K, bool pairs = false) { auto m = load_matrix(f_, n, N, K, pairs); return {mem_.put<int8_t>(m.w), mem_.put<float>(m.scale)}; }
    Fp16 fp16(const std::string& n, size_t N, size_t K, bool bias = true) { auto w = f_.floats(n + ".weight"); if (w.size() != N * K) throw std::runtime_error(n + " has an unexpected size"); half* d = mem_.put<half>(pack_half(w.data(), N, K, false)); floats_[n] = {d, int(N), int(K), false, {{n, 0, int(N)}}}; return {d, bias ? mem_.put<float>(vec(n + ".bias", N)) : nullptr}; }
    struct Part { std::string name; int first, rows; }; struct Float { half* w = nullptr; int N = 0, K = 0; bool pairs = false; std::vector<Part> parts; bool changed = false, now = false; };
    std::vector<float> whole(const Float& m) const { std::vector<float> w; for (auto& p : m.parts) { auto x = f_.floats(p.name + ".weight"); w.insert(w.end(), x.begin(), x.end()); } return w; }
    // A control file's own way in: the part for the maps goes to the card, the part for the picture comes back. usual: the model's.
    std::vector<float> way_in(const Lora& l, Memory& m, const std::vector<float>& usual) {
        const auto all = l.way_in(); auto w = usual; fits(all, usual, l.way_in_bias().size()); std::vector<float> maps(size_t(DIM) * 2 * LATENT);
        for (size_t n = 0; n < DIM; n++) { std::copy_n(&all[n * 3 * LATENT], LATENT, &w[n * LATENT]); std::copy_n(&all[n * 3 * LATENT + LATENT], 2 * LATENT, &maps[n * 2 * LATENT]); }
        guide_in_ = {m.put<half>(pack_half(maps.data(), DIM, 2 * LATENT, false)), nullptr}; return w;
    }
    // One pair of matrices for all LoRAs of a layer: the ranks stand side by side, the strengths are in the second matrix.
    Low low(Memory& m, const std::vector<std::pair<const Lora*, float>>& set, const std::vector<Part>& parts, int N, int K, bool pairs) {
        int r = 0; for (auto& p : parts) for (auto& [lora, s] : set) if (auto* d = lora->find(p.name)) if (s != 0) r += d->rank; if (!r) return {}; const int R = (r + 15) / 16 * 16; std::vector<float> a(size_t(R) * K, 0.0f), b(size_t(N) * R, 0.0f); int at = 0;
        for (auto& p : parts) for (auto& [lora, s] : set) if (auto* d = lora->find(p.name)) if (s != 0) { auto x = lora->down(*d), y = lora->up(*d); if (x.size() != size_t(d->rank) * K || y.size() != size_t(p.rows) * d->rank) throw std::runtime_error("the LoRA's " + p.name + " has an unexpected size");
            // Both matrices get the same size of numbers, which keeps the products within fp16.
            double sx = 0, sy = 0; for (float v : x) sx += double(v) * v; for (float v : y) sy += double(v) * v; const float f = sx > 0 && sy > 0 ? float(std::sqrt(std::sqrt(sy / y.size() / (sx / x.size())))) : 1.0f, g = s * d->scale / f;
            for (size_t i = 0; i < x.size(); i++) a[size_t(at) * K + i] = x[i] * f; for (int n = 0; n < p.rows; n++) for (int j = 0; j < d->rank; j++) b[size_t(p.first + n) * R + at + j] = y[size_t(n) * d->rank + j] * g; at += d->rank; }
        return {m.put<half>(pack_half(a.data(), R, K, false)), m.put<half>(pack_half(b.data(), N, R, pairs)), R};
    }
    template <int K, Tail F> void mat(const Int8& m, const Low& l, const half* in, int N, int S, void* out, const float* gate = nullptr) {
        if (!l.rank) { matrix<K, F>(q_, m.w, m.s, N, bytes_, scale_, S, out, gate); return; }
        dense<Out::Half>(q_, l.a, nullptr, in, K, l.rank, S, lx_); matrix<K, F, true>(q_, m.w, m.s, N, bytes_, scale_, S, out, gate, l.b, lx_, l.rank);
    }
    // The factors of the queries and keys, and whether they keep every score below 60 (attention<true>).
    bool norms(const std::string& p, float*& qw, float*& kw) { auto a = vec(p + "q_norm.weight", HD), b = vec(p + "k_norm.weight", HD); float x = 0, y = 0; for (float v : a) x = std::max(x, std::fabs(v)); for (float v : b) y = std::max(y, std::fabs(v)); for (auto& v : a) v *= 0.08838834764831845f; qw = mem_.put<float>(a); kw = mem_.put<float>(b); return double(x) * y * std::sqrt(double(HD)) < 60; }
    void attend(bool bound, int n, int S) { if (bound && XMX) attention<true>(q_, qs_, ks_, vs_, n, S, a_, room_); else attention<false>(q_, qs_, ks_, vs_, n, S, a_, room_); }
    // The picture's tokens stand after the prompt on the second axis, their rows and columns count from the middle on the third and fourth. 16 frequencies per axis.
    // A reference stands between the two, spread over the same area, with 1 on the first axis. alone: only the reference.
    static std::vector<float> positions(int h, int w, int text, int S, int rh = 0, int rw = 0, bool alone = false) {
        std::vector<float> r(size_t(S) * HD, 0.0f); double f[16]; for (int b = 0; b < 16; b++) f[b] = std::pow(10000.0, -b / 16.0);
        for (int t = 0; t < S; t++) { double c[4] = {0, 0, 0, 0}; const int k = alone ? t : t - h * w, R = rh * rw; if (!alone && t < h * w) { c[1] = text; c[2] = t / w - (h - 1) / 2.0; c[3] = t % w - (w - 1) / 2.0; } else if (k < R) { c[0] = 1; c[1] = text; c[2] = (k / rw + 0.5) * h / rh - h / 2.0; c[3] = (k % rw + 0.5) * w / rw - w / 2.0; } else c[1] = k - R;
            for (int a = 0; a < 4; a++) for (int b = 0; b < 16; b++) { r[size_t(t) * HD + a * 16 + b] = float(std::cos(c[a] * f[b])); r[size_t(t) * HD + 64 + a * 16 + b] = float(std::sin(c[a] * f[b])); } }
        return r;
    }
    std::unique_ptr<Memory> guide_; half* maps_ = nullptr; Fp16 guide_in_{};
    sycl::queue q_; Memory mem_; Weights f_; int most_; std::vector<Layer> layers_; std::vector<Block> blocks_; Fp16 text_in_, picture_in_, picture_out_, time0_, time2_, shared_, head_; std::vector<float> out_norm_; std::vector<std::vector<float>> steps_;
    float *x_, *scale_, *turn_, *latent_; half *y_, *qs_, *ks_, *a_, *plain_, *lx_ = nullptr, *room_ = nullptr, *kept_ = nullptr; size_t held_ = 0; int rows_ = 0; std::map<std::string, Float> floats_; std::unique_ptr<Memory> low_; bf16* vs_; int8_t* bytes_;
};
} // namespace b4a::moss
