// ACE-Step's song planner on the Arc: a Qwen3 language model of 1.7 billion parameters that writes a song's description and then, five times a second, a code for how
// the music goes. It always writes two songs side by side, one with the caption and one without, and what it chooses is their difference made larger.
#pragma once
#include <chrono>
#include <functional>
#include "engine_ace.hpp"

namespace b4a::ace {
class Planner {
public:
    static constexpr int SLOTS = 64, LAYERS = 28, FIRST_CODE = 151669, CODES = 64000, WORDS = 151669;  // the vocabulary: words and signs, then the codes
    Planner(sycl::queue& q, const std::string& path, bool wide = false) : q_(q), mem_(q), f_(path), wide_(wide) {
        f_.prefix = f_.find("embed_tokens.weight") ? "" : "model."; auto* t = f_.find("embed_tokens.weight"); if (!t || t->type != "BF16" || t->dims.size() != 2 || t->dims[1] != WIDE || t->dims[0] < FIRST_CODE + CODES || !f_.find("layers.27.mlp.up_proj.weight") || f_.find("layers.28.mlp.up_proj.weight")) throw std::runtime_error(path + " is not ACE-Step's planner of 1.7B");
        vocab_ = int(t->dims[0]); stack_ = std::make_unique<Stack<WIDE, DEEP>>(mem_, f_, "", LAYERS, wide); head_ = big_matrix(mem_, f_, {{"embed_tokens", size_t(vocab_)}}, WIDE, wide); one_ = mem_.put<float>(std::vector<float>(WIDE, 1.0f)); back_ = mem_.put<float>(std::vector<float>(WIDE, BACK));
        x_ = mem_.dev<float>(2 * WIDE); z_ = mem_.dev<int8_t>(8 * DEEP * 2); s_ = mem_.dev<float>(8); y_ = mem_.dev<half>(2 * DEEP); a_ = mem_.dev<half>(2 * QW); score_ = mem_.dev<float>(2 * size_t(head_.N)); in_ = sycl::aligned_alloc_host<float>(4096, SLOTS * 2 * WIDE, q_); seen_ = sycl::aligned_alloc_host<float>(4096, 2 * size_t(head_.N), q_); if (!in_ || !seen_) throw std::runtime_error("no pinned system RAM");
    }
    ~Planner() { sycl::free(in_, q_); sycl::free(seen_, q_); }
    Planner(const Planner&) = delete; Planner& operator=(const Planner&) = delete;
    size_t vram() const { return mem_.used + (past_ ? past_->used : 0); }
    // Both songs start again with these prompts; up to `more` tokens will follow.
    void begin(Room& R, const std::vector<int> prompt[2], int more) {
        if (const int room = pad(int(std::max(prompt[0].size(), prompt[1].size())) + more); room > room_) { room_ = 0; for (int s = 0; s < 2; s++) { k_[s].clear(); v_[s].clear(); } past_.reset(); past_ = std::make_unique<Memory>(q_); turn_ = R.way.put<float>(*past_, rope(room)); for (int s = 0; s < 2; s++) for (int i = 0; i < LAYERS; i++) { k_[s].push_back(past_->dev<half>(size_t(room) * VW)); v_[s].push_back(past_->dev<bf16>(size_t(room) * VW)); } room_ = room; }
        for (int s = 0; s < 2; s++) { const int n = int(prompt[s].size()), T = pad(n); if (n < 1 || T > room_ || T > R.most) throw std::runtime_error("the lyrics are too long for the planner"); std::vector<float> x(size_t(T) * WIDE, 0.0f); for (int i = 0; i < n; i++) word(prompt[s][i], &x[size_t(i) * WIDE]); R.way.up(x.data(), R.x, x.size() * 4);
            stack_->run(R, n, turn_, See::Past, See::Past, [&](int i) { return Stack<WIDE, DEEP>::Kept{k_[s][i], v_[s][i], room_}; }); carry(q_, R.x + size_t(n - 1) * WIDE, x_ + size_t(s) * WIDE, WIDE * 4).wait_and_throw(); n_[s] = n; }
    }
    void step(int token) {  // the same token for both
        if (n_[0] >= room_ || n_[1] >= room_) throw std::runtime_error("the planner has no room for a longer song"); if (slot_ == SLOTS) { q_.wait_and_throw(); slot_ = 0; } float* x = in_ + size_t(slot_++) * 2 * WIDE; word(token, x); std::copy_n(x, WIDE, x + WIDE); carry(q_, x, x_, 2 * WIDE * 4); const int at[2] = {n_[0], n_[1]}; n_[0]++; n_[1]++; constexpr int QKV = QW + 2 * VW;
        for (int i = 0; i < LAYERS; i++) { auto& l = stack_->layers[i]; half* const k[2] = {k_[0][i], k_[1][i]}; bf16* const v[2] = {v_[0][i], v_[1][i]};
            feed2<WIDE, true>(x_, l.n1); multiply2<WIDE, Tail::Store>(l.qkv, y_); append(q_, y_ + QW, QKV, l.h.k, turn_, at, room_, k, v); look_back(q_, y_, QKV, l.h.q, turn_, n_, room_, k, v, a_); feed2<QW, false>(a_, nullptr); multiply2<QW, Tail::Add>(l.o, x_, one_);
            feed2<WIDE, true>(x_, l.n2); multiply2<WIDE, Tail::Swish>(l.up, y_); feed2<DEEP, false>(y_, nullptr); multiply2<DEEP, Tail::Add>(l.down, x_, back_); }
    }
    // The scores of `count` tokens from `first` on: out[0] for the song with the caption, out[1] without.
    void scores(int first, int count, std::vector<float> out[2]) {
        const int r0 = first / 16 * 16, rows = (first + count - r0 + 15) / 16 * 16; feed2<WIDE, true>(x_, stack_->norm()); const size_t bytes = wide_ ? 2 : 1; Big m = head_; m.w = static_cast<char*>(m.w) + size_t(r0) * WIDE * bytes; if (m.s) m.s += r0; m.N = rows; multiply2<WIDE, Tail::Situ>(m, score_); carry(q_, score_, seen_, 2 * size_t(rows) * 4).wait_and_throw(); q_.throw_asynchronous(); slot_ = 0;
        for (int s = 0; s < 2; s++) { out[s].assign(seen_ + size_t(s) * rows + (first - r0), seen_ + size_t(s) * rows + (first - r0) + count); } if (!std::isfinite(out[0][0]) || !std::isfinite(out[1][0])) throw std::runtime_error("the planner met a value that is not a number");
    }
    // For measuring: the seconds of each kernel of a layer, run `times` times in a row.
    void measure(int times, const std::function<void(const char*, double)>& tell) {
        auto& l = stack_->layers[0]; half* const k[2] = {k_[0][0], k_[1][0]}; bf16* const v[2] = {v_[0][0], v_[1][0]}; const int at[2] = {n_[0], n_[1]}, n[2] = {n_[0] + 1, n_[1] + 1}; constexpr int QKV = QW + 2 * VW; Big codes = head_; codes.N = CODES;
        auto run = [&](const char* name, auto f) { q_.wait(); const auto t = std::chrono::steady_clock::now(); for (int i = 0; i < times; i++) f(); q_.wait_and_throw(); tell(name, std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count() / times); };
        run("input 2048, normalized", [&] { feed2<WIDE, true>(x_, l.n1); }); run("input 6144", [&] { feed2<DEEP, false>(y_, nullptr); }); run("queries, keys, values", [&] { multiply2<WIDE, Tail::Store>(l.qkv, y_); }); run("append", [&] { append(q_, y_ + QW, QKV, l.h.k, turn_, at, room_, k, v); }); run("attention", [&] { look_back(q_, y_, QKV, l.h.q, turn_, n, room_, k, v, a_); });
        run("attention's way out", [&] { multiply2<QW, Tail::Add>(l.o, x_, one_); }); run("feed-forward up", [&] { multiply2<WIDE, Tail::Swish>(l.up, y_); }); run("feed-forward down", [&] { multiply2<DEEP, Tail::Add>(l.down, x_, back_); }); run("scores of the codes", [&] { multiply2<WIDE, Tail::Situ>(codes, score_); });
    }
    void probe(Room& R, int token, const std::function<void(const char*, const std::vector<float>&, const std::vector<float>&)>& tell) {
        std::vector<float> x(128 * size_t(WIDE), 0.0f); word(token, x.data()); word(token, x.data() + WIDE); auto& l = stack_->layers[0]; R.way.up(x.data(), x_, 2 * WIDE * 4); R.way.up(x.data(), R.x, x.size() * 4); std::vector<float> a(2 * WIDE), b(a); R.way.down(x_, a.data(), a.size() * 4); R.way.down(R.x, b.data(), b.size() * 4); tell("input", a, b);
        feed2<WIDE, true>(x_, l.n1); feed<WIDE, true, float>(R, wide_, R.x, l.n1, R.zero, 128); std::vector<uint8_t> u(WIDE * 16), w(u); R.way.down(z_, u.data(), u.size()); R.way.down(R.z, w.data(), w.size()); std::vector<float> c, d; for (int k = 0; k < WIDE; k++) { const size_t i = wide_ ? size_t(k / 16) * 128 + k % 16 : size_t(k / 32) * 256 + k % 32; if (wide_) { c.push_back(reinterpret_cast<sycl::half*>(u.data())[i]); d.push_back(reinterpret_cast<sycl::half*>(w.data())[i]); } else { c.push_back(reinterpret_cast<int8_t*>(u.data())[i]); d.push_back(reinterpret_cast<int8_t*>(w.data())[i]); } } tell("prepared", c, d);
        multiply2<WIDE, Tail::Store>(l.qkv, y_); multiply<WIDE, Tail::Store>(R, l.qkv, 128, R.y); tell("queries, keys, values", R.read(y_, 8192), R.read(R.y, 8192));
    }
    // For checks: the first song's key and value of one token in a layer, [2][8 heads][128].
    std::vector<float> past(int layer, int t) { std::vector<sycl::half> k(size_t(room_) * VW); std::vector<bf16> v(k.size()); q_.memcpy(k.data(), k_[0][layer], k.size() * 2); q_.memcpy(v.data(), v_[0][layer], v.size() * 2).wait_and_throw(); std::vector<float> o; const size_t plane = size_t(room_) * HD;
        for (int h = 0; h < VH; h++) for (int d = 0; d < HD; d++) o.push_back(k[h * plane + size_t(t / 8) * 8 * HD + d / 16 * 128 + d % 16 / 2 * 16 + t % 8 * 2 + d % 2]); for (int h = 0; h < VH; h++) for (int c = 0; c < HD; c++) o.push_back(float(v[h * plane + size_t(t / 16) * 16 * HD + c / 8 * 128 + t % 16 / 2 * 16 + c % 8 * 2 + t % 2])); return o; }
    int length(int song) const { return n_[song]; }
private:
    template <int K, bool NORM, class In> void feed2(const In* x, const float* mul) { if (wide_) prepare<K, NORM, true, In>(q_, x, mul, z_, s_); else prepare<K, NORM, false, In>(q_, x, mul, z_, s_); }
    template <int K, Tail F> void multiply2(const Big& m, void* out, const float* gate = nullptr) { if (wide_) few<K, F, true>(q_, m.w, nullptr, m.N, z_, nullptr, out, gate); else few<K, F, false>(q_, m.w, m.s, m.N, z_, s_, out, gate); }
    void word(int id, float* to) const { if (id < 0 || id >= vocab_) throw std::runtime_error("a token beyond the vocabulary"); uint16_t h[WIDE]; f_.read(f_.at("embed_tokens.weight"), h, uint64_t(id) * WIDE * 2, WIDE * 2); for (int k = 0; k < WIDE; k++) { const uint32_t u = uint32_t(h[k]) << 16; std::memcpy(to + k, &u, 4); } }
    sycl::queue& q_; Memory mem_; std::unique_ptr<Memory> past_; SafeTensors f_; bool wide_; int room_ = 0, vocab_ = 0, n_[2] = {0, 0}; std::unique_ptr<Stack<WIDE, DEEP>> stack_; Big head_; float *turn_ = nullptr, *one_, *back_, *x_, *s_, *score_; float *in_ = nullptr, *seen_ = nullptr; int slot_ = 0; int8_t* z_; half *y_, *a_; std::vector<half*> k_[2]; std::vector<bf16*> v_[2];
};
} // namespace b4a::ace
