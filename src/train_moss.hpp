// Training a LoRA for MOSS-Image on its int8 weights. Going forward is the engine's own way, with the LoRA beside the weights; each layer's input is kept. Going back, a layer is
// worked out once more from that input, then its gradients run through it in the opposite order (kernels_train.hpp). The int8 matrices are only read.
#pragma once
#include <chrono>
#include "slots_train.hpp"

namespace b4a::train {
class MossTrainer : public moss::Engine {
public:
    std::map<std::string, double>* laps = nullptr;  // for tests: where the time goes. Waiting for each part makes the whole slower
    bool fine = true;  // gradients pass the int8 matrices as 16 bits in two rounds, not as 8 in one
    MossTrainer(sycl::queue q, const std::string& path, int most_tokens, int rank, float alpha, bool eight) : Engine(std::move(q), path, most_tokens), more_(q_), slots(q_, more_, rank, alpha, eight) {
        for (int i = 0; i < LAYERS; i++) { const std::string p = "layers." + std::to_string(i) + ".proj."; at_.push_back(slots.add({{p + "q", 0, DIM}, {p + "k", DIM, DIM}, {p + "v", 2 * DIM, DIM}}, 3 * DIM, DIM)); slots.add({{p + "o", 0, DIM}}, DIM, DIM); slots.add({{p + "ffn_up_gate", 0, 2 * FF}}, 2 * FF, DIM, true); slots.add({{p + "ffn_down", 0, DIM}}, DIM, FF);
            const auto low = [&](int k) { auto& s = slots.all()[at_[i] + k]; return Low{s.fa, s.fb, s.R}; }; auto& l = layers_[i]; l.lqkv = low(0); l.lo = low(1); l.lup = low(2); l.ldown = low(3); }
        const size_t S = size_t(most_), D = DIM; lx_ = more_.dev<half>(S * slots.widest()); lg_ = more_.dev<float>(S * slots.widest()); for (int i = 0; i < LAYERS; i++) keep_.push_back(more_.dev<float>(S * D));
        gx_ = more_.dev<float>(S * D); gd_ = more_.dev<float>(S * 2 * FF); t_ = more_.dev<float>(S * FF); u_ = more_.dev<half>(S * 2 * FF); yf_ = more_.dev<half>(S * FF); hi_ = more_.dev<int8_t>(S * 2 * FF); lo_ = more_.dev<int8_t>(S * 2 * FF); logs_ = more_.dev<float>(S * HEADS); sums_ = more_.dev<float>(S * HEADS); rd_ = more_.dev<half>(S * 2 * D); kp_ = more_.dev<half>(S * D); qp_ = more_.dev<half>(S * D); for (auto& b : b_) b = more_.dev<bf16>(S * D);
        { const float* w = more_.put<float>(f_.floats("final_linear_video.weight")); out_ = more_.dev<bf16>(size_t(LATENT) * D); across<bf16>(q_, w, LATENT, DIM, 1.0f, out_); } q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used + more_.used; }
    // One picture: latent with its noise, [128][h][w], the time number `which` of times(), and what the model should answer. Adds to the gradients those of weight * sum((answer - target)^2) / 2
    // and returns the mean of (answer - target)^2.
    double learn(const float* latent, const Prompt& p, size_t which, const float* target, float weight = 1.0f) {
        const int P = p.h * p.w, n = P + p.n, S = pad(n); const size_t D = DIM; lap("between"); if (p.rh) throw std::runtime_error("no training with a reference picture"); shifts(which); const int Q = begin(latent, P, S); q_.memcpy(x_ + size_t(P) * D, p.rows, size_t(p.n) * D * 4);
        layers(p.rope, n, S, [&](int i) { q_.memcpy(keep_[i], x_, size_t(S) * D * 4); }); const float* gf = turn_ + size_t(LAYERS) * 2 * D + 3 * D; to_half<true>(q_, x_, gf + D, gf + 2 * D, DIM, Q, a_); dense<Out::Float>(q_, picture_out_.w, nullptr, a_, DIM, LATENT, Q, latent_);
        std::vector<float> o(size_t(Q) * LATENT); q_.memcpy(o.data(), latent_, o.size() * 4).wait_and_throw(); double loss = 0; for (int t = 0; t < Q; t++) for (int k = 0; k < LATENT; k++) { float& v = o[size_t(t) * LATENT + k]; if (t >= P) { v = 0; continue; } v -= target[size_t(k) * P + t]; loss += double(v) * v; v *= weight; }
        if (!std::isfinite(loss)) throw std::runtime_error("the image model left the range of numbers"); q_.memcpy(gd_, o.data(), o.size() * 4).wait_and_throw(); q_.fill(gx_, 0.0f, size_t(S) * D); small<false>(q_, out_, gd_, LATENT, DIM, Q, t_); unnorm(q_, x_, gf + D, t_, DIM, Q, gx_);
        lap("forward"); for (int i = LAYERS; i-- > 0;) { again(i, p.rope, n, S); behind(i, p.rope, n, S); if (i % 8 == 0) q_.wait_and_throw(); } q_.throw_asynchronous(); return loss / (double(P) * LATENT);
    }
    std::vector<float> gradient(int S) { std::vector<float> g(size_t(S) * DIM); q_.memcpy(g.data(), gx_, g.size() * 4).wait_and_throw(); return g; }  // of the first layer's input, for tests
private:
    void lap(const char* what) { if (!laps) return; q_.wait_and_throw(); const double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); if (at_time_ > 0) (*laps)[what] += t - at_time_; at_time_ = t; }
    double at_time_ = 0;
    Memory more_;
public:
    Slots slots;
private:
    // Layer i once more from its kept input, leaving behind what the way back needs: y_ (q, k, v), qs_, ks_, vs_, logs_, a_ (the attention's result), x_ (the rows between attention and feed-forward), u_, yf_.
    void again(int i, const float* rope, int n, int S) {
        const size_t D = DIM; const float *sa = turn_ + size_t(LAYERS) * 2 * D, *sf = sa + D, *ga = sf + D, *ma = turn_ + size_t(i) * 2 * D, *mf = ma + D; auto& l = layers_[i]; q_.memcpy(x_, keep_[i], size_t(S) * D * 4);
        quantize<DIM, true, float>(q_, x_, ma, sa, S, bytes_, scale_); to_half<true>(q_, x_, ma, sa, DIM, S, plain_); mat<DIM, Tail::Store>(l.qkv, l.lqkv, plain_, 3 * DIM, S, y_); heads(q_, y_, l.qw, l.kw, rope, S, qs_, ks_, vs_);
        if (l.bound) attention<true, false, HEADS, true>(q_, qs_, ks_, vs_, n, S, a_, nullptr, 1, nullptr, 0, -1, 0, logs_); else attention<false, false, HEADS, true>(q_, qs_, ks_, vs_, n, S, a_, nullptr, 1, nullptr, 0, -1, 0, logs_);
        quantize<DIM, false, half>(q_, a_, nullptr, nullptr, S, bytes_, scale_); mat<DIM, Tail::Add>(l.o, l.lo, a_, DIM, S, x_, ga); quantize<DIM, true, float>(q_, x_, mf, sf, S, bytes_, scale_); to_half<true>(q_, x_, mf, sf, DIM, S, plain_); mat<DIM, Tail::Store>(l.up, l.lup, plain_, 2 * FF, S, u_); bend(q_, u_, FF, S, yf_); lap("again");
    }
    // gx_, the gradient of the layer's result, becomes that of its input.
    void behind(int i, const float* rope, int n, int S) {
        const size_t D = DIM; const float *sa = turn_ + size_t(LAYERS) * 2 * D, *sf = sa + D, *ga = sf + D, *gf = ga + D, *ma = turn_ + size_t(i) * 2 * D, *mf = ma + D; auto& l = layers_[i]; const Slot* s = &slots.all()[at_[i]];
        gated(q_, gx_, gf, DIM, S, gd_); through(l.down, s[3], yf_, S); lap("down"); unbend(q_, u_, t_, FF, S, gd_); through(l.up, s[2], plain_, S); unnorm(q_, x_, mf, t_, DIM, S, gx_); lap("up");
        gated(q_, gx_, ga, DIM, S, gd_); through(l.o, s[1], a_, S); lap("o"); const float* go = t_; const half* v = y_ + 2 * D; ready(q_, y_, DIM, l.qw, l.kw, rope, S, rd_); dots(q_, go, a_, HEADS, S, S, sums_);
        lay<Lay::Plain>(q_, rd_ + D, 2 * D, HEADS, S, kp_); lay<Lay::Pairs>(q_, rd_, 2 * D, HEADS, S, qp_); lay<Lay::Plain>(q_, go, D, HEADS, S, b_[0]); lay<Lay::Pairs>(q_, go, D, HEADS, S, b_[1]); lay<Lay::Down>(q_, go, D, HEADS, S, b_[2]); lay<Lay::Plain>(q_, v, 3 * D, HEADS, S, b_[3]); lay<Lay::Pairs>(q_, v, 3 * D, HEADS, S, b_[4]); lay<Lay::Down>(q_, rd_, 2 * D, HEADS, S, b_[5]); lay<Lay::Down>(q_, rd_ + D, 2 * D, HEADS, S, b_[6]);
        lap("attention: orders"); unattend<Side::Ask>(q_, qs_, b_[0], ks_, b_[4], b_[6], logs_, sums_, HEADS, S, n, S, n, gd_, 3 * D); lap("attention: queries"); unattend<Side::Key>(q_, kp_, b_[3], qp_, b_[1], b_[5], logs_, sums_, HEADS, S, n, S, n, gd_ + D, 3 * D); lap("attention: keys"); unattend<Side::Value>(q_, kp_, b_[3], qp_, b_[1], b_[2], logs_, sums_, HEADS, S, n, S, n, gd_ + 2 * D, 3 * D); lap("attention: values");
        unready(q_, y_, DIM, l.qw, l.kw, rope, S, gd_); to_half<true>(q_, keep_[i], ma, sa, DIM, S, plain_); through(l.qkv, s[0], plain_, S); unnorm(q_, keep_[i], ma, t_, DIM, S, gx_); lap("qkv");
    }
    // t_ = the gradient of h, which went into the matrix and its LoRA, from gd_, that of what came out.
    void through(const Int8& m, const Slot& s, const half* h, int S) {
        if (fine) { lap("small things"); grade<true>(q_, gd_, m.s, s.N, S, hi_, lo_, scale_); lap("to bytes"); back<false>(q_, m.w, s.N, s.K, hi_, scale_, S, t_, 256.0f); back<true>(q_, m.w, s.N, s.K, lo_, scale_, S, t_, 1.0f); } else { grade<false>(q_, gd_, m.s, s.N, S, hi_, lo_, scale_); back<false>(q_, m.w, s.N, s.K, hi_, scale_, S, t_, 1.0f); }
        lap("int8 matrices back"); turn(q_, t_, s.K, S); slots.back(s, h, gd_, S, t_, lx_, lg_);
    }
    std::vector<int> at_; std::vector<float*> keep_; float *gx_, *gd_, *t_, *lg_, *logs_, *sums_; half *u_, *yf_, *rd_, *kp_, *qp_; bf16 *b_[7], *out_; int8_t *hi_, *lo_;
};
} // namespace b4a::train
