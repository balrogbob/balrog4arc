// The LoRAs that are being trained: for each large matrix W of the image model two small ones, so that it answers (W + scale B A) x. They are kept as floats, the forward pass gets them in
// fp16 and the way back in bf16, packed anew after each step of the optimizer.
#pragma once
#include <random>
#include "engine_moss.hpp"
#include "kernels_train.hpp"

namespace b4a::train {
struct Part { std::string name; int first = 0, rows = 0; };  // a LoRA of its own within a joined matrix: its name, and which rows of the matrix it changes
struct Slot {
    std::vector<Part> parts; int N = 0, K = 0, R = 0, rank = 0; bool pairs = false;  // R: all parts' ranks side by side, filled up to a multiple of 16
    float *up = nullptr, *down = nullptr, *gup = nullptr, *gdown = nullptr;  // [N][R] and [K][R], and their gradients
    half *fa = nullptr, *fb = nullptr; bf16 *ba = nullptr, *bb = nullptr;
    void *m[2]{}, *v[2]{}; float* top[2]{};
    // A part without a name is a place that the matrix leaves empty: it takes part in the counting of ranks, but never changes.
    int used() const { return int(parts.size()) * rank; } int split() const { return parts.size() > 1 ? parts[0].rows : 0; }
    size_t count() const { size_t n = 0; for (auto& p : parts) if (!p.name.empty()) n += size_t(p.rows + K) * rank; return n; }
};
class Slots {
public:
    static constexpr float LESS = 1.0f / 32;  // the first matrix is made smaller and the second larger by this, so that a young LoRA's tiny numbers keep their digits in fp16
    Slots(sycl::queue& q, moss::Memory& mem, int rank, float alpha, bool eight) : q_(q), mem_(mem), rank_(rank), scale_(alpha / float(rank)), eight_(eight) { if (rank < 1 || rank > 128) throw std::runtime_error("the rank must be from 1 to 128"); if (!(alpha > 0)) throw std::runtime_error("alpha must be above 0"); }
    int add(std::vector<Part> parts, int N, int K, bool pairs = false) {
        Slot s; s.N = N; s.K = K; s.rank = rank_; s.pairs = pairs; s.parts = std::move(parts); s.R = (s.used() + 15) / 16 * 16; const size_t n = size_t(N) * s.R, k = size_t(K) * s.R;
        s.up = mem_.dev<float>(n); s.down = mem_.dev<float>(k); s.gup = mem_.dev<float>(n); s.gdown = mem_.dev<float>(k); s.fa = mem_.dev<half>(k); s.fb = mem_.dev<half>(n); s.ba = mem_.dev<bf16>(k); s.bb = mem_.dev<bf16>(n);
        for (int i = 0; i < 2; i++) { const size_t c = i ? k : n; if (eight_) { s.m[i] = mem_.dev<int8_t>(c); s.v[i] = mem_.dev<int8_t>(c); s.top[i] = mem_.dev<float>(c / 128); q_.fill(s.top[i], 0.0f, c / 128); } else { s.m[i] = mem_.dev<float>(c); s.v[i] = mem_.dev<float>(c); } q_.memset(s.m[i], 0, eight_ ? c : c * 4); q_.memset(s.v[i], 0, eight_ ? c : c * 4); }
        q_.fill(s.up, 0.0f, n); q_.fill(s.down, 0.0f, k); q_.wait_and_throw(); widest_ = std::max(widest_, s.R); largest_ = std::max({largest_, n, k}); all_.push_back(std::move(s)); return int(all_.size()) - 1;
    }
    // Random first matrices, zeros in the second: the LoRA changes nothing yet.
    void begin(uint64_t seed) { std::mt19937_64 r(seed); for (auto& s : all_) { const float most = 1.0f / std::sqrt(float(s.K)); std::uniform_real_distribution<float> d(-most, most); std::vector<float> a(size_t(s.K) * s.R, 0.0f); for (int p = 0; p < s.used(); p++) for (int k = 0; k < s.K; k++) a[size_t(k) * s.R + p] = d(r); q_.memcpy(s.down, a.data(), a.size() * 4).wait_and_throw(); q_.fill(s.up, 0.0f, size_t(s.N) * s.R); } clear(); pack(); }
    void clear() { for (auto& s : all_) { q_.fill(s.gup, 0.0f, size_t(s.N) * s.R); q_.fill(s.gdown, 0.0f, size_t(s.K) * s.R); } }
    void pack() { for (auto& s : all_) { across<half>(q_, s.down, s.K, s.R, LESS, s.fa); along<bf16>(q_, s.down, s.K, s.R, LESS, s.ba); along<half>(q_, s.up, s.N, s.R, scale_ / LESS, s.fb); across<bf16>(q_, s.up, s.N, s.R, scale_ / LESS, s.bb); } }
    // Back through scale B A for T tokens. h: [T][K] what went in, g: [T][N] the gradient of what came out. gx[T][K] += the gradient of h; the LoRA's own gradients add up. lx, lg: room, [T][widest()].
    void back(const Slot& s, const half* h, const float* g, int T, float* gx, half* lx, float* lg) {
        dense<Out::Half>(q_, s.fa, nullptr, h, s.K, s.R, T, lx); small<false>(q_, s.bb, g, s.N, s.R, T, lg);
        outer(q_, g, s.N, lx, s.R, T, s.gup, scale_ / LESS, s.split(), s.rank); outer(q_, h, s.K, lg, s.R, T, s.gdown, LESS); if (gx) small<true>(q_, s.ba, lg, s.R, s.K, T, gx);
    }
    // The length of all gradients together, times by.
    double length(float by) {
        if (!sums_) sums_ = mem_.dev<float>(largest_ / 4096 + 1); double t = 0; std::vector<float> v; for (auto& s : all_) for (int i = 0; i < 2; i++) { const size_t n = size_t(i ? s.K : s.N) * s.R, c = (n + 4095) / 4096; v.resize(c); squares(q_, i ? s.gdown : s.gup, n, sums_); q_.memcpy(v.data(), sums_, c * 4).wait_and_throw(); for (float x : v) t += x; } return std::sqrt(t) * by; }
    void update(const Adam& a) {
        for (size_t k = 0; k < all_.size(); k++) { auto& s = all_[k]; for (int i = 0; i < 2; i++) { const uint32_t seed = uint32_t((uint64_t(a.step) * 1000003u + k * 2 + i) * 2246822519u); float *w = i ? s.down : s.up, *g = i ? s.gdown : s.gup; const int n = i ? s.K : s.N, part = i ? 0 : s.split(); if (eight_) adam<true>(q_, w, g, n, s.R, s.m[i], s.v[i], s.top[i], a, s.used(), part, s.rank, seed); else adam<false>(q_, w, g, n, s.R, s.m[i], s.v[i], nullptr, a, s.used(), part, s.rank, seed); } }
        clear(); pack(); q_.wait_and_throw(); q_.throw_asynchronous();
    }
    // One part's matrices as files hold them: down [rank][K], up [rows][rank].
    void get(const Slot& s, size_t part, std::vector<float>& down, std::vector<float>& up, bool gradients = false) {
        std::vector<float> a(size_t(s.K) * s.R), b(size_t(s.N) * s.R); q_.memcpy(a.data(), gradients ? s.gdown : s.down, a.size() * 4); q_.memcpy(b.data(), gradients ? s.gup : s.up, b.size() * 4).wait_and_throw(); const auto& p = s.parts.at(part); const int r0 = int(part) * s.rank;
        down.resize(size_t(s.rank) * s.K); up.resize(size_t(p.rows) * s.rank); for (int k = 0; k < s.K; k++) for (int r = 0; r < s.rank; r++) down[size_t(r) * s.K + k] = a[size_t(k) * s.R + r0 + r];
        for (int n = 0; n < s.N; n++) { const int f = int(source_row(n, s.N, s.pairs)) - p.first; if (f >= 0 && f < p.rows) for (int r = 0; r < s.rank; r++) up[size_t(f) * s.rank + r] = b[size_t(n) * s.R + r0 + r]; } }
    void set(const Slot& s, size_t part, const std::vector<float>& down, const std::vector<float>& up) {  // pack() must follow
        std::vector<float> a(size_t(s.K) * s.R), b(size_t(s.N) * s.R); q_.memcpy(a.data(), s.down, a.size() * 4); q_.memcpy(b.data(), s.up, b.size() * 4).wait_and_throw(); const auto& p = s.parts.at(part); const int r0 = int(part) * s.rank; if (down.size() != size_t(s.rank) * s.K || up.size() != size_t(p.rows) * s.rank) throw std::runtime_error(p.name + " has an unexpected size");
        for (int k = 0; k < s.K; k++) for (int r = 0; r < s.rank; r++) a[size_t(k) * s.R + r0 + r] = down[size_t(r) * s.K + k]; for (int n = 0; n < s.N; n++) { const int f = int(source_row(n, s.N, s.pairs)) - p.first; if (f >= 0 && f < p.rows) for (int r = 0; r < s.rank; r++) b[size_t(n) * s.R + r0 + r] = up[size_t(f) * s.rank + r]; }
        q_.memcpy(s.down, a.data(), a.size() * 4); q_.memcpy(s.up, b.data(), b.size() * 4).wait_and_throw(); }
    // Everything that training changes, to go on later: the matrices and the optimizer's averages.
    void keep(std::ostream& o) { each([&](void* p, size_t n) { std::vector<char> b(n); q_.memcpy(b.data(), p, n).wait_and_throw(); o.write(b.data(), std::streamsize(n)); }); if (!o) throw std::runtime_error("cannot write the state of the training; is the drive full?"); }
    void load(std::istream& f) { each([&](void* p, size_t n) { std::vector<char> b(n); f.read(b.data(), std::streamsize(n)); if (!f) throw std::runtime_error("the saved state of the training is cut off"); q_.memcpy(p, b.data(), n).wait_and_throw(); }); clear(); pack(); q_.wait_and_throw(); }
    std::vector<Slot>& all() { return all_; }
    int widest() const { return widest_; }
    size_t count() const { size_t n = 0; for (auto& s : all_) n += s.count(); return n; }
private:
    template <class F> void each(const F& f) { for (auto& s : all_) for (int i = 0; i < 2; i++) { const size_t c = size_t(i ? s.K : s.N) * s.R; f(i ? s.down : s.up, c * 4); f(s.m[i], eight_ ? c : c * 4); f(s.v[i], eight_ ? c : c * 4); if (eight_) f(s.top[i], c / 128 * 4); } }
    sycl::queue& q_; moss::Memory& mem_; int rank_, widest_ = 0; float scale_; bool eight_; size_t largest_ = 0; std::vector<Slot> all_; float* sums_ = nullptr;
};
} // namespace b4a::train
