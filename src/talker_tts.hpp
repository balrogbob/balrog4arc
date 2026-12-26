// Qwen3-TTS's two language models on the Arc: the talker, 28 layers wide, which writes the first code of every 80 ms of speech, and a small one of 5 layers that writes the other 15,
// one after the other. The layers are the same as those of ACE-Step's planner, whose kernels serve here for one token at a time.
#pragma once
#include <functional>
#include "engine_ace.hpp"
#include "host_tts.hpp"

namespace b4a::tts {
using ace::bf16; using ace::half; using ace::HD; using ace::QW; using ace::Tail; using ace::VW;
// The same on every device. A frame is: scores(), start() with the code chosen from them, next() for 14 further codes, and step() with the row for the talker that all 16 make.
class Talker {
public:
    static constexpr int LAYERS = 28, FINE = 5, SCORES = 3072;
    virtual ~Talker() = default;
    virtual size_t vram() const = 0;
    virtual void begin(const Rows& prompt, int more) = 0;  // [n][width]; up to `more` steps will follow
    virtual void scores(Rows& out) = 0;                    // of the first code, after the prompt or the last step
    virtual void start(int code, Rows& out) = 0;           // the first code; gives the scores of the second
    virtual void next(int book, int code, Rows& out) = 0;  // the code of this book, 1 to 14; gives the scores of the one after it
    virtual void step(const float* row) = 0;
    const Tables* tables = nullptr;
};
inline int talker_width(const SafeTensors& f) { const auto& t = f.at("talker.codec_head.weight"); if (t.dims.size() != 2 || t.dims[0] != Talker::SCORES || (t.dims[1] != 2048 && t.dims[1] != 1024)) throw std::runtime_error(f.path + " is not a Qwen3-TTS model of 0.6B or 1.7B"); return int(t.dims[1]); }

template <int D, int FF> class TalkerOn : public Talker {
    using Large = ace::Stack<D, FF>; using Small = ace::Stack<1024, 3072>; static constexpr int SLOTS = 8, NEAR = 128;
public:
    TalkerOn(sycl::queue& q, const SafeTensors& f, const Tables& t, bool wide = true) : q_(q), mem_(q), room_(std::make_unique<ace::Room>(q, 1024)), large_(mem_, f, "talker.model.", LAYERS, wide), small_(mem_, f, "talker.code_predictor.model.", FINE, true) {
        tables = &t; head_ = ace::big_matrix(mem_, f, {{"talker.codec_head", SCORES}}, D, wide); for (int i = 0; i < 15; i++) heads_[i] = ace::big_matrix(mem_, f, {{"talker.code_predictor.lm_head." + std::to_string(i), CODE}}, FD, true);
        Rows w, b(FD, 0.0f); if (D != FD) { w = checked(f, "talker.code_predictor.small_to_mtp_projection.weight", size_t(FD) * D); b = checked(f, "talker.code_predictor.small_to_mtp_projection.bias", FD); } else { w.assign(size_t(FD) * D, 0.0f); for (size_t i = 0; i < FD; i++) w[i * D + i] = 1; }
        way_.w = mem_.put<half>(moss::pack_half(w.data(), FD, D, false)); way_.N = FD; way_.K = D; bias_ = mem_.put<float>(b); one_ = mem_.put<float>(Rows(D, 1.0f)); back_ = mem_.put<float>(Rows(D, ace::BACK));
        x_ = mem_.dev<float>(2 * D); f_ = mem_.dev<float>(2 * FD); z_ = mem_.dev<int8_t>(8 * FF * 2); s_ = mem_.dev<float>(8); y_ = mem_.dev<half>(2 * QW + 2 * VW + std::max(8 * D, 2 * FF)); a_ = mem_.dev<half>(2 * QW); score_ = mem_.dev<float>(2 * SCORES + 1024); q_.memset(z_, 0, size_t(8) * FF * 2).wait_and_throw();
        near_ = room_->way.template put<float>(mem_, ace::rope(NEAR)); for (int i = 0; i < FINE; i++) { fk_.push_back(blank<half>(mem_, size_t(NEAR) * VW)); fv_.push_back(blank<bf16>(mem_, size_t(NEAR) * VW)); }
        in_ = sycl::aligned_alloc_host<float>(4096, SLOTS * D, q_); seen_ = sycl::aligned_alloc_host<float>(4096, SCORES, q_); if (!in_ || !seen_) throw std::runtime_error("no pinned system RAM");
        // What the small model is given for each code, worked out once.
        given_ = mem_.dev<float>(size_t(15) * CODE * FD); for (size_t at = 0; at < size_t(15) * CODE; at += 1024) { const float* from = at < CODE ? &t.first[at * D] : &t.rest[(at - CODE) * D]; room_->rows(from, 1024, 1024, D, room_->a); ace::dense<moss::Out::Float>(q_, static_cast<half*>(way_.w), bias_, room_->a, D, FD, 1024, given_ + at * FD); } q_.wait_and_throw();
    }
    ~TalkerOn() override { try { q_.wait(); } catch (...) {} sycl::free(in_, q_); sycl::free(seen_, q_); }
    size_t vram() const override { return mem_.used + room_->mem.used + (past_ ? past_->used : 0); }
    void begin(const Rows& prompt, int more) override {
        const int n = int(prompt.size() / D), T = ace::pad(n), all = ace::pad(n + more); if (n < 1) throw std::runtime_error("nothing to say"); q_.wait_and_throw();
        if (T > room_->most) { room_.reset(); room_ = std::make_unique<ace::Room>(q_, T); }
        if (all > have_) { k_.clear(); v_.clear(); have_ = 0; past_.reset(); past_ = std::make_unique<ace::Memory>(q_); turn_ = room_->way.template put<float>(*past_, ace::rope(all)); for (int i = 0; i < LAYERS; i++) { k_.push_back(blank<half>(*past_, size_t(all) * VW)); v_.push_back(blank<bf16>(*past_, size_t(all) * VW)); } have_ = all; }
        Rows x = prompt; x.resize(size_t(T) * D, 0.0f); room_->way.up(x.data(), room_->x, x.size() * 4); large_.run(*room_, n, turn_, ace::See::Past, ace::See::Past, [&](int i) { return typename Large::Kept{k_[i], v_[i], have_}; }); ace::carry(q_, room_->x + size_t(n - 1) * D, x_, D * 4).wait_and_throw(); n_ = n;
    }
    void scores(Rows& out) override { ace::prepare<D, true, true, float>(q_, x_, large_.norm(), hidden(), s_, 1); if (large_.wide) few<D, Tail::Situ, true>(head_, score_, nullptr, hidden()); else { feed<D, true, float>(large_.wide, x_, large_.norm()); few<D, Tail::Situ, false>(head_, score_, nullptr); } tell(SCORES, out); }
    void start(int code, Rows& out) override {  // hidden() still holds the talker's last row behind its norm
        ace::few<D, Tail::Situ, true>(q_, way_.w, nullptr, FD, hidden(), nullptr, f_, bias_); fine(0); give(0, code); fine(1); say(0, out); }
    void next(int book, int code, Rows& out) override { give(book, code); fine(book + 1); say(book, out); }
    void step(const float* row) override { if (n_ >= have_) throw std::runtime_error("there is no room for longer speech"); float* x = in_ + size_t(slot_) * D; slot_ = (slot_ + 1) % SLOTS; std::copy_n(row, D, x); ace::carry(q_, x, x_, D * 4); for (int i = 0; i < LAYERS; i++) layer<D, FF>(large_, i, x_, k_[i], v_[i], n_, have_, turn_); n_++; }
private:
    template <class T> T* blank(ace::Memory& m, size_t n) { T* p = m.dev<T>(n); q_.memset(p, 0, n * sizeof(T)).wait_and_throw(); return p; }
    half* hidden() { return y_ + 2 * QW + 2 * VW; }  // [width / 16][8][16]: a place that the small model's layers leave alone
    void give(int book, int code) { if (code < 0 || code >= CODE) throw std::runtime_error("a code beyond 2047"); ace::carry(q_, given_ + (size_t(book) * CODE + code) * FD, f_, FD * 4); }
    void fine(int at) { for (int i = 0; i < FINE; i++) layer<1024, 3072>(small_, i, f_, fk_[i], fv_[i], at, NEAR, near_); }
    void say(int book, Rows& out) { feed<FD, true, float>(true, f_, small_.norm()); few<FD, Tail::Situ, true>(heads_[book], score_, nullptr); tell(CODE, out); }
    void tell(int n, Rows& out) { ace::carry(q_, score_, seen_, size_t(n) * 4).wait_and_throw(); q_.throw_asynchronous(); out.assign(seen_, seen_ + n); if (!std::isfinite(out[0])) throw std::runtime_error("the speech model met a value that is not a number"); }
    template <int K, bool NORM, class In> void feed(bool wide, const In* x, const float* mul) { if (wide) ace::prepare<K, NORM, true, In>(q_, x, mul, z_, s_, 1); else ace::prepare<K, NORM, false, In>(q_, x, mul, z_, s_, 1); }
    template <int K, Tail F, bool WIDE> void few(const ace::Big& m, void* out, const float* gate, const void* z = nullptr) { ace::few<K, F, WIDE>(q_, m.w, m.s, m.N, z ? z : z_, s_, out, gate); }
    template <int K, Tail F> void times(bool wide, const ace::Big& m, void* out, const float* gate = nullptr) { if (wide) few<K, F, true>(m, out, gate); else few<K, F, false>(m, out, gate); }
    template <int W, int F> void layer(const ace::Stack<W, F>& s, int i, float* x, half* key, bf16* val, int at, int room, const float* turn) {
        auto& l = s.layers[i]; half* const k[2] = {key, key}; bf16* const v[2] = {val, val}; const int a[2] = {at, at}, n[2] = {at + 1, at + 1}; constexpr int QKV = QW + 2 * VW; const bool w = s.wide;
        feed<W, true, float>(w, x, l.n1); times<W, Tail::Store>(w, l.qkv, y_); ace::append(q_, y_ + QW, QKV, l.h.k, turn, a, room, k, v, 1); ace::look_back(q_, y_, QKV, l.h.q, turn, n, room, k, v, a_, 1); feed<QW, false, half>(w, a_, nullptr); times<QW, Tail::Add>(w, l.o, x, one_);
        feed<W, true, float>(w, x, l.n2); times<W, Tail::Swish>(w, l.up, y_); feed<F, false, half>(w, y_, nullptr); times<F, Tail::Add>(w, l.down, x, back_); }
    sycl::queue& q_; ace::Memory mem_; std::unique_ptr<ace::Room> room_; std::unique_ptr<ace::Memory> past_; Large large_; Small small_; ace::Big head_, heads_[15], way_; float *bias_, *one_, *back_, *x_, *f_, *s_, *score_, *near_, *turn_ = nullptr, *given_, *in_ = nullptr, *seen_ = nullptr; int8_t* z_; half *y_, *a_; std::vector<half*> k_, fk_; std::vector<bf16*> v_, fv_; int have_ = 0, n_ = 0, slot_ = 0;
};
inline std::unique_ptr<Talker> open_talker(sycl::queue& q, const SafeTensors& f, const Tables& t, bool wide = true) { if (talker_width(f) == 2048) return std::make_unique<TalkerOn<2048, 6144>>(q, f, t, wide); return std::make_unique<TalkerOn<1024, 3072>>(q, f, t, wide); }
} // namespace b4a::tts
