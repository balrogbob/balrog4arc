// Training a LoRA for Anima, like train_moss.hpp: forward with the LoRA beside the int8 weights, each block's input kept, and back through a block that is worked out once more. A block has three
// parts: attention among the picture's tokens, attention to the prompt, whose keys and values have LoRAs as well, and a feed-forward.
#pragma once
#include "engine_anima.hpp"
#include "slots_train.hpp"

namespace b4a::train {
class AnimaTrainer : public anima::Engine {
    static constexpr int D = anima::AD, H = anima::AH, F = anima::AF, TD = anima::TD, SPOT = anima::SPOT;
public:
    bool fine = true;  // as in MossTrainer
    AnimaTrainer(sycl::queue q, const std::string& path, int most_tokens, int most_words, int rank, float alpha, bool eight) : Engine(std::move(q), path, most_tokens, false), more_(q_), slots(q_, more_, rank, alpha, eight), words_(std::max(pad(most_words), pad(anima::TEXTS))) {
        for (int i = 0; i < anima::AL; i++) { const std::string p = "blocks." + std::to_string(i) + ".", s = p + "self_attn.", c = p + "cross_attn."; slots.add({{s + "q_proj", 0, D}, {s + "k_proj", D, D}, {s + "v_proj", 2 * D, D}}, 3 * D, D); slots.add({{s + "output_proj", 0, D}}, D, D);
            slots.add({{c + "q_proj", 0, D}}, D, D); slots.add({{"", 0, D}, {c + "k_proj", D, D}, {c + "v_proj", 2 * D, D}}, 3 * D, TD); slots.add({{c + "output_proj", 0, D}}, D, D); slots.add({{p + "mlp.layer1", 0, F}}, F, D); slots.add({{p + "mlp.layer2", 0, D}}, D, F); }
        const size_t S = size_t(most_), K = size_t(words_), L = std::max(S, K), B = size_t(D); lx_ = more_.dev<half>(L * slots.widest()); lg_ = more_.dev<float>(L * slots.widest()); for (int i = 0; i < anima::AL; i++) keep_.push_back(more_.dev<float>(S * B)); x1_ = more_.dev<float>(S * B);
        gx_ = more_.dev<float>(S * B); gd_ = more_.dev<float>(S * F); gk_ = more_.dev<float>(K * 3 * B); t_ = more_.dev<float>(S * F); u_ = more_.dev<half>(S * F); yf_ = more_.dev<half>(S * F); hi_ = more_.dev<int8_t>(S * F); lo_ = more_.dev<int8_t>(S * F); logs_ = more_.dev<float>(S * H); sums_ = more_.dev<float>(S * H); rd_ = more_.dev<half>(L * 2 * B);
        p0_ = more_.dev<half>(S * B); p1_ = more_.dev<half>(S * B); p2_ = more_.dev<half>(S * B); ac_ = more_.dev<half>(S * B); yc_ = more_.dev<half>(S * B); qc_ = more_.dev<half>(S * B); yk_ = more_.dev<half>(K * 3 * B); kc_ = more_.dev<half>(K * B); qk_ = more_.dev<half>(K * B); vk_ = more_.dev<bf16>(K * B); rows_ = more_.dev<half>(K * TD); wb_ = more_.dev<int8_t>(K * TD); ws_ = more_.dev<float>(K);
        kp_ = more_.dev<half>(L * B); qp_ = more_.dev<half>(S * B); for (auto& b : b_) b = more_.dev<bf16>(L * B); std::vector<float> still(K * 128, 0.0f); for (size_t t = 0; t < K; t++) std::fill_n(&still[t * 128], 64, 1.0f); still_ = more_.put<float>(still);
        { const float* w = more_.put<float>(f_.floats("final_layer.linear.weight")); back_out_ = more_.dev<bf16>(size_t(SPOT) * B); across<bf16>(q_, w, SPOT, D, 1.0f, back_out_); } q_.wait_and_throw();
    }
    size_t vram() const { return mem_.used + more_.used; }
    // The prompt of the steps to come: the text adapter's rows, [n][1024], filled up with zeros to 512 as the model knows it.
    void words(const std::vector<float>& rows) { const int n = int(rows.size() / TD); if (n < 1 || n > words_) throw std::runtime_error("the prompt is empty or too long"); K_ = std::max(pad(n), pad(anima::TEXTS)); std::vector<sycl::half> h(size_t(K_) * TD, sycl::half(0.0f)); for (size_t i = 0; i < rows.size(); i++) h[i] = rows[i]; q_.memcpy(rows_, h.data(), h.size() * 2).wait_and_throw(); }
    // One step for a picture; latent and out: [16][2 h][2 w].
    void paint(const float* latent, size_t which, float* out) { forward(latent, which, false); std::vector<float> o(size_t(pad(h_ * w_)) * SPOT); q_.memcpy(o.data(), latent_, o.size() * 4).wait_and_throw(); q_.throw_asynchronous(); each([&](size_t pixel, size_t, size_t spot) { out[pixel] = o[spot]; }); }
    // As MossTrainer::learn(): adds up the gradients of weight * sum((answer - target)^2) / 2 and returns the mean of (answer - target)^2.
    double learn(const float* latent, size_t which, const float* target, float weight = 1.0f) {
        forward(latent, which, true); const int P = h_ * w_, S = pad(P); std::vector<float> o(size_t(S) * SPOT), g(o.size(), 0.0f); q_.memcpy(o.data(), latent_, o.size() * 4).wait_and_throw(); double loss = 0; each([&](size_t pixel, size_t, size_t spot) { const float d = o[spot] - target[pixel]; loss += double(d) * d; g[spot] = d * weight; }); if (!std::isfinite(loss)) throw std::runtime_error("the image model left the range of numbers");
        q_.memcpy(gd_, g.data(), g.size() * 4).wait_and_throw(); q_.fill(gx_, 0.0f, size_t(S) * D); small<false>(q_, back_out_, gd_, SPOT, D, S, t_); unnorm<true>(q_, x_, turn_ + size_t(anima::AL) * 9 * D + D, t_, D, S, gx_);
        for (int i = anima::AL; i-- > 0;) { q_.memcpy(x_, keep_[i], size_t(S) * D * 4); block(i, P, S, true); behind(i, P, S); if (i % 8 == 0) q_.wait_and_throw(); } q_.throw_asynchronous(); return loss / (double(P) * SPOT);
    }
    std::vector<float> gradient(int S) { std::vector<float> g(size_t(S) * D); q_.memcpy(g.data(), gx_, g.size() * 4).wait_and_throw(); return g; }  // of the first block's input, for tests
private:
    Memory more_;
public:
    Slots slots;
private:
    // f(the number's place in the latent picture, in the input's rows, in the output's rows)
    template <class G> void each(const G& f) const { const size_t W = size_t(w_) * 2, Y = size_t(h_) * 2; for (int t = 0; t < h_ * w_; t++) for (int c = 0; c < 16; c++) for (int k = 0; k < 4; k++) f((c * Y + t / w_ * 2 + k / 2) * W + t % w_ * 2 + k % 2, size_t(t) * SPOT + c * 4 + k, size_t(t) * SPOT + k * 16 + c); }
    void forward(const float* latent, size_t which, bool keep) {
        const int P = h_ * w_, S = pad(P); if (!P || !K_) throw std::runtime_error("no size or no prompt was set"); std::vector<sycl::half> in(size_t(S) * SPOT, sycl::half(0.0f)); each([&](size_t pixel, size_t spot, size_t) { in[spot] = latent[pixel]; });
        q_.wait_and_throw(); q_.memcpy(turn_, steps_.at(which).data(), TURN * 4); q_.memcpy(a_, in.data(), in.size() * 2).wait_and_throw(); dense<Out::Float>(q_, in_, nullptr, a_, SPOT, D, S, x_);
        for (int i = 0; i < anima::AL; i++) { if (keep) q_.memcpy(keep_[i], x_, size_t(S) * D * 4); block(i, P, S, false); } const float* f = turn_ + size_t(anima::AL) * 9 * D; to_half<2>(q_, x_, f + D, f, D, S, a_); dense<Out::Float>(q_, out_, nullptr, a_, D, SPOT, S, latent_);
    }
    // A matrix and its LoRA. h: what goes in, as fp16; z and zs: the same in 8 bits.
    template <int K, Tail M> void mat(const ace::Big& m, const Slot& s, const half* h, const int8_t* z, const float* zs, int T, void* out, const float* gate = nullptr) { dense<Out::Half>(q_, s.fa, nullptr, h, K, s.R, T, lx_); matrix<K, M, true>(q_, static_cast<const int8_t*>(m.w), m.s, m.N, z, zs, T, out, gate, s.fb, lx_, s.R); }
    template <bool LOG> void look(bool bound, const half* qs, const half* k, const bf16* v, int n, int KS, int S, half* to) {
        const int all = H * (S / 64), some = std::max(1, std::min(all, (1 << 24) / KS)); for (int g = 0; g < all; g += some) { const int c = std::min(some, all - g); if (bound) attention<true, false, H, LOG>(q_, qs, k, v, n, KS, to, nullptr, 1, nullptr, g, c, S, logs_); else attention<false, false, H, LOG>(q_, qs, k, v, n, KS, to, nullptr, 1, nullptr, g, c, S, logs_); } }
    // Block i. again: on the way back; then it stops before the last matrix. It leaves behind what behind() needs, but not the logarithms of the first attention, which share their place with the second's.
    void block(int i, int P, int S, bool again) {
        const auto& l = layers_[i]; const Slot* L = &slots.all()[size_t(i) * 7]; const float *s = turn_ + size_t(i) * 9 * D, *c = s + 3 * D, *f = c + 3 * D; const size_t B = D;
        to_half<2>(q_, x_, s + B, s, D, S, p0_); quantize<D, 2, float>(q_, x_, s + B, s, S, bytes_, scale_); mat<D, Tail::Store>(l.qkv, L[0], p0_, bytes_, scale_, S, y_); pixal::heads_at<H, 128, true, true>(q_, y_, zeros_, l.qw, l.kw, turns_, 0, S, S, qs_, ks_, vs_); look<false>(l.bound, qs_, ks_, vs_, P, S, S, a_);
        quantize<D, 0, half>(q_, a_, nullptr, nullptr, S, bytes_, scale_); mat<D, Tail::Add>(l.o, L[1], a_, bytes_, scale_, S, x_, s + 2 * B); if (again) q_.memcpy(x1_, x_, size_t(S) * B * 4);
        to_half<2>(q_, x_, c + B, c, D, S, p1_); quantize<D, 2, float>(q_, x_, c + B, c, S, bytes_, scale_); mat<D, Tail::Store>(l.cq, L[2], p1_, bytes_, scale_, S, yc_); ace::queries(q_, yc_, D, l.cqw, nullptr, S, qc_);
        quantize<TD, 0, half>(q_, rows_, nullptr, nullptr, K_, wb_, ws_); mat<TD, Tail::Store>(l.ckv, L[3], rows_, wb_, ws_, K_, yk_); pixal::heads_at<H, 128, true, true>(q_, yk_, zeros_, l.ckw, l.ckw, still_, 0, K_, K_, qk_, kc_, vk_); if (again) look<true>(l.cbound, qc_, kc_, vk_, K_, K_, S, ac_); else look<false>(l.cbound, qc_, kc_, vk_, K_, K_, S, ac_);
        quantize<D, 0, half>(q_, ac_, nullptr, nullptr, S, bytes_, scale_); mat<D, Tail::Add>(l.co, L[4], ac_, bytes_, scale_, S, x_, c + 2 * B);
        to_half<2>(q_, x_, f + B, f, D, S, p2_); quantize<D, 2, float>(q_, x_, f + B, f, S, bytes_, scale_); mat<D, Tail::Store>(l.up, L[5], p2_, bytes_, scale_, S, u_); q_.memcpy(yf_, u_, size_t(S) * F * 2); pixal::gelu(q_, yf_, size_t(S) * F); if (again) return;
        quantize<F, 0, half>(q_, yf_, nullptr, nullptr, S, bytes_, scale_); mat<F, Tail::Add>(l.down, L[6], yf_, bytes_, scale_, S, x_, f + 2 * B);
    }
    // gx_, the gradient of the block's result, becomes that of its input.
    void behind(int i, int P, int S) {
        const auto& l = layers_[i]; const Slot* L = &slots.all()[size_t(i) * 7]; const float *s = turn_ + size_t(i) * 9 * D, *c = s + 3 * D, *f = c + 3 * D; const size_t B = D; const int K = K_; const half* rk = rd_ + B;
        gated(q_, gx_, f + 2 * B, D, S, gd_); through(l.down, L[6], yf_, S); q_.memcpy(gd_, t_, size_t(S) * F * 4); ungelu(q_, u_, gd_, size_t(S) * F); through(l.up, L[5], p2_, S); unnorm<true>(q_, x_, f + B, t_, D, S, gx_);
        // the attention to the prompt: its keys and values come from the prompt's rows, which need no gradient
        gated(q_, gx_, c + 2 * B, D, S, gd_); through(l.co, L[4], ac_, S); dots(q_, t_, ac_, H, S, S, sums_); lay<Lay::Plain>(q_, t_, B, H, S, b_[0]); lay<Lay::Pairs>(q_, t_, B, H, S, b_[1]); lay<Lay::Down>(q_, t_, B, H, S, b_[2]); ready(q_, yc_, D, l.cqw, l.ckw, nullptr, S, rd_, true, 0, B); lay<Lay::Pairs>(q_, rd_, 2 * B, H, S, qp_); lay<Lay::Down>(q_, rd_, 2 * B, H, S, b_[5]);
        ready(q_, yk_, D, l.cqw, l.ckw, nullptr, K, rd_, true, 1); lay<Lay::Plain>(q_, rk, 2 * B, H, K, kp_); lay<Lay::Down>(q_, rk, 2 * B, H, K, b_[6]); lay<Lay::Plain>(q_, yk_ + 2 * B, 3 * B, H, K, b_[3]); lay<Lay::Pairs>(q_, yk_ + 2 * B, 3 * B, H, K, b_[4]); q_.fill(gk_, 0.0f, size_t(K) * 3 * B);
        unattend<Side::Ask>(q_, qc_, b_[0], kc_, b_[4], b_[6], logs_, sums_, H, S, P, K, K, gd_, B); unattend<Side::Key>(q_, kp_, b_[3], qp_, b_[1], b_[5], logs_, sums_, H, K, K, S, P, gk_ + B, 3 * B); unattend<Side::Value>(q_, kp_, b_[3], qp_, b_[1], b_[2], logs_, sums_, H, K, K, S, P, gk_ + 2 * B, 3 * B);
        unready(q_, yk_, D, l.cqw, l.ckw, nullptr, K, gk_, true, 1); slots.back(L[3], rows_, gk_, K, nullptr, lx_, lg_); unready(q_, yc_, D, l.cqw, l.ckw, nullptr, S, gd_, true, 0, B); through(l.cq, L[2], p1_, S); unnorm<true>(q_, x1_, c + B, t_, D, S, gx_);
        // the attention among the picture's tokens; the logarithms of its sums are worked out now
        look<true>(l.bound, qs_, ks_, vs_, P, S, S, a_); gated(q_, gx_, s + 2 * B, D, S, gd_); through(l.o, L[1], a_, S); dots(q_, t_, a_, H, S, S, sums_); ready(q_, y_, D, l.qw, l.kw, turns_, S, rd_, true); const half* v = y_ + 2 * B;
        lay<Lay::Plain>(q_, rk, 2 * B, H, S, kp_); lay<Lay::Pairs>(q_, rd_, 2 * B, H, S, qp_); lay<Lay::Plain>(q_, t_, B, H, S, b_[0]); lay<Lay::Pairs>(q_, t_, B, H, S, b_[1]); lay<Lay::Down>(q_, t_, B, H, S, b_[2]); lay<Lay::Plain>(q_, v, 3 * B, H, S, b_[3]); lay<Lay::Pairs>(q_, v, 3 * B, H, S, b_[4]); lay<Lay::Down>(q_, rd_, 2 * B, H, S, b_[5]); lay<Lay::Down>(q_, rk, 2 * B, H, S, b_[6]);
        unattend<Side::Ask>(q_, qs_, b_[0], ks_, b_[4], b_[6], logs_, sums_, H, S, P, S, P, gd_, 3 * B); unattend<Side::Key>(q_, kp_, b_[3], qp_, b_[1], b_[5], logs_, sums_, H, S, P, S, P, gd_ + B, 3 * B); unattend<Side::Value>(q_, kp_, b_[3], qp_, b_[1], b_[2], logs_, sums_, H, S, P, S, P, gd_ + 2 * B, 3 * B);
        unready(q_, y_, D, l.qw, l.kw, turns_, S, gd_, true); through(l.qkv, L[0], p0_, S); unnorm<true>(q_, keep_[i], s + B, t_, D, S, gx_);
    }
    // t_ = the gradient of h, which went into the matrix and its LoRA, from gd_, that of what came out.
    void through(const ace::Big& m, const Slot& s, const half* h, int S) {
        const auto* w = static_cast<const int8_t*>(m.w); if (fine) { grade<true>(q_, gd_, m.s, s.N, S, hi_, lo_, scale_); back<false>(q_, w, s.N, s.K, hi_, scale_, S, t_, 256.0f); back<true>(q_, w, s.N, s.K, lo_, scale_, S, t_, 1.0f); } else { grade<false>(q_, gd_, m.s, s.N, S, hi_, lo_, scale_); back<false>(q_, w, s.N, s.K, hi_, scale_, S, t_, 1.0f); } turn(q_, t_, s.K, S); slots.back(s, h, gd_, S, t_, lx_, lg_); }
    const int words_; int K_ = 0; std::vector<float*> keep_; float *x1_, *gx_, *gd_, *gk_, *t_, *lg_, *logs_, *sums_, *ws_, *still_; half *lx_, *u_, *yf_, *rd_, *p0_, *p1_, *p2_, *ac_, *yc_, *qc_, *yk_, *kc_, *qk_, *rows_, *kp_, *qp_; bf16 *vk_, *b_[7], *back_out_; int8_t *hi_, *lo_, *wb_;
};
} // namespace b4a::train
