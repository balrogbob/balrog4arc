// Reads the same made-up conversation with each model's usual cache format and with the smaller ones: scores and answers must agree as far as so few bits allow.
// For the engines of Mistral 5, Inkling, Ling, Hy4 and Muse. No model needed, a few seconds.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "kernels_inkling.hpp"
#include "kernels_ling.hpp"
#include "kernels_muse.hpp"
using namespace b4a;
static std::mt19937 rng(7); static int bad = 0, done = 0; static sycl::queue* Q; static std::vector<void*> held;
template <class T> static T* dev(size_t n) { T* p = sycl::aligned_alloc_device<T>(4096, n + 256, *Q); if (!p) throw std::runtime_error("out of VRAM"); held.push_back(p); Q->memset(p, 0, (n + 256) * sizeof(T)).wait(); return p; }
static std::vector<float> numbers(size_t n, float s = 1) { std::normal_distribution<float> d(0, s); std::vector<float> v(n); for (float& x : v) x = d(rng); return v; }
template <class T> static T* up(const std::vector<T>& v) { T* p = dev<T>(v.size()); Q->memcpy(p, v.data(), v.size() * sizeof(T)).wait(); return p; }
static float* noise(size_t n, float s = 1) { return up(numbers(n, s)); }
template <class T> static std::vector<float> down(const T* p, size_t n) { std::vector<T> v(n); Q->wait_and_throw(); Q->memcpy(v.data(), p, n * sizeof(T)).wait(); return std::vector<float>(v.begin(), v.end()); }
static void clear() { Q->wait(); for (void* p : held) sycl::free(p, *Q); held.clear(); }
static void near_to(const std::string& what, const std::vector<float>& a, const std::vector<float>& b, double room) {
    double e = 0, z = 0; bool fine = a.size() == b.size(); for (size_t i = 0; fine && i < a.size(); i++) { const double x = a[i], y = b[i]; if (!std::isfinite(y)) fine = false; if (x < -1e29 && y < -1e29) continue; e += (x - y) * (x - y); z += x * x; }
    const double r = std::sqrt(e / std::max(z, 1e-30)); fine = fine && z > 0 && r <= room; done++; bad += !fine; printf("  %s %s: off by %.4f, at most %.2f\n", fine ? "ok   " : "WRONG", what.c_str(), r, room); }
struct Got { std::vector<float> index, scores, answers; };

// ---- Mistral 5: 16 heads, one key and value of 256 per token, an index of 128 values.
template <int BITS> static Got mistral(int upto, int n, const std::vector<float*>& x) {
    using namespace nemo; auto& q = *Q; const int rows = (upto + 1023) / 1024 * 1024 + 1024; Cache c{dev<int8_t>(size_t(rows) * HD * BITS / 8), dev<int8_t>(size_t(rows) * HD * BITS / 8), dev<int8_t>(size_t(rows) * ID * BITS / 8), dev<float>(rows), dev<float>(rows), dev<float>(rows)}; nemo::Win* win = dev<nemo::Win>(1);
    auto place = [&](int pos) { nemo::Win h{}; h.pos = pos; h.cell = pos; q.wait(); q.memcpy(win, &h, sizeof h).wait(); }; for (int p = 0; p < upto; p += 64) { place(p); const size_t at = size_t(p % 4096); keep_kv<BITS>(q, std::min(64, upto - p), x[0] + at * HD, x[1] + at * HD, x[2] + at * ID, x[3], x[4], c, win, false); }
    place(upto - n); int8_t *xi = dev<int8_t>(size_t(16) * IH * ID), *qi = dev<int8_t>(size_t(16) * QH * HD); float *xs = dev<float>(16 * IH), *qs = dev<float>(16 * QH), *sc = dev<float>(size_t(n) * rows), *w = dev<float>(size_t(n) * QH * TOP), *ao = dev<float>(size_t(n) * QH * HD); int* ids = dev<int>(size_t(n) * TOP);
    ask<ID, IH, BITS>(q, n, x[5], x[6], 0.044194173824159216f, xi, xs); score<BITS>(q, n, rows, xi, xs, c, sc, win, 0, false);
    for (int t = 0; t < n; t++) { std::vector<int> v(TOP, -1); const int m = upto - n + t + 1; for (int i = 0; i < std::min(TOP, m); i++) v[i] = m <= TOP ? i : int((size_t(i) * 7919) % size_t(m)); q.wait(); q.memcpy(ids + size_t(t) * TOP, v.data(), TOP * 4).wait(); }  // the same rows for both formats
    ask<HD, QH, BITS>(q, n, x[7], nullptr, 1.0f / 16, qi, qs); weigh<BITS>(q, n, qi, qs, ids, c, w); if (n <= 8) nemo::blend<16, BITS>(q, n, w, ids, c, ao); else nemo::blend<4, BITS>(q, n, w, ids, c, ao); if constexpr (BITS < 8) tq_unmix<HD / 16>(q, size_t(n) * QH, ao);
    Got g; if (upto > TOP) g.index = down(sc, size_t(n) * rows); g.scores = down(w, size_t(n) * QH * TOP); g.answers = down(ao, size_t(n) * QH * HD); return g; }
static void mistral(int upto, int n) {
    using namespace nemo; printf("Mistral, %d tokens, the last %d ask\n", upto, n); std::vector<float*> x = {noise(size_t(4096) * HD), noise(size_t(4096) * HD), noise(size_t(4096) * ID), noise(ID), noise(ID, 0.1f), noise(size_t(n) * IH * ID), up(std::vector<float>(size_t(n) * IH, 1.0f)), noise(size_t(n) * QH * HD)};
    auto a = mistral<8>(upto, n, x); auto look = [&](const std::string& name, const Got& b, double i, double s, double v) { if (upto > TOP) near_to(name + ", index", a.index, b.index, i); near_to(name + ", scores", a.scores, b.scores, s); near_to(name + ", answers", a.answers, b.answers, v); };
    look("tq4", mistral<4>(upto, n, x), 0.14, 0.13, 0.2); look("tq3", mistral<3>(upto, n, x), 0.26, 0.24, 0.37); look("tq2", mistral<2>(upto, n, x), 0.45, 0.42, 0.62); clear(); }

// ---- Inkling: 24 heads on 8 keys and values of 128, a layer that sees everything.
template <int BITS> static Got inkling(int upto, int n, const std::vector<float*>& x) {
    using namespace ink; auto& q = *Q; const size_t rows = size_t(upto + 191) / 64 * 64; ink::Cache c{dev<int8_t>(rows * KV * BITS / 8), dev<int8_t>(rows * KV * BITS / 8), dev<half>(rows * KVH), dev<half>(rows * KVH), 0x7FFFFFFF}; ink::Win* win = dev<ink::Win>(1); float* past = dev<float>(size_t(PAST) * CHANNELS);
    auto place = [&](int pos) { ink::Win h{}; h.pos = pos; q.wait(); q.memcpy(win, &h, sizeof h).wait(); }; for (int p = 0; p < upto; p += 8) { place(p); const size_t at = size_t(p % 2048); ink::keep_kv<BITS>(q, std::min(8, upto - p), x[0] + at * KV, x[1] + at * KV, x[2], x[3], nullptr, nullptr, past, c, win); }
    place(upto - n); const int n8 = (n + 7) / 8 * 8; int8_t* qi = dev<int8_t>(size_t(n8) * QD); float *qs = dev<float>(size_t(n8) * H), *tau = up(std::vector<float>(n8, 1.0f)), *ao = dev<float>(size_t(n8) * QD), *sink = up(std::vector<float>(size_t(n8) * H, -4.0f)); half *ro = dev<half>(size_t(n8) * H * REL), *pb = dev<half>(size_t(n8) * H * BIAS_ROW), *curves = dev<half>(size_t(EXTENT) * REL);
    ink::ask<BITS>(q, n, x[4], x[5], H * REL, x[6], x[7], true, qi, qs, ro, tau); position_bias(q, n, ro, curves, false, pb); if (n <= 8) ink::attend<8, BITS>(q, n, false, qi, qs, pb, sink, H, c, ao, win); else ink::attend<1, BITS>(q, n, false, qi, qs, pb, sink, H, c, ao, win); if constexpr (BITS < 8) tq_unmix<8>(q, size_t(n) * H, ao);
    Got g; g.answers = down(ao, size_t(n) * QD); return g; }
static void inkling(int upto, int n) {
    using namespace ink; printf("Inkling, %d tokens, the last %d ask\n", upto, n); std::vector<float*> x = {noise(size_t(2048 + 8) * KV), noise(size_t(2048 + 8) * KV), noise(size_t(CONV) * KV, 0.1f), noise(size_t(CONV) * KV, 0.1f), noise(size_t(n) * QD), noise(size_t(n) * H * REL), up(std::vector<float>(QD, 1.0f)), up(std::vector<float>(size_t(H) * REL, 1.0f))};
    auto a = inkling<8>(upto, n, x); near_to("tq4, answers", a.answers, inkling<4>(upto, n, x).answers, 0.2); near_to("tq3, answers", a.answers, inkling<3>(upto, n, x).answers, 0.37); near_to("tq2, answers", a.answers, inkling<2>(upto, n, x).answers, 0.62); clear(); }

// ---- Hy4 and Ling: rows of 512 compressed values and a position key of 64, whose matrices are mixed instead of the questions and answers. V: values per head.
struct Mla { std::vector<float*> x; std::vector<float> m; int* places; int V, NP; };
static std::pair<const half*, const half*> matrices(const Mla& a, bool mixed) {
    using hy4::LATENT; constexpr int H = 32; const int R = a.NP + a.V; std::vector<float> m = a.m; if (mixed) tq_mix_host(m.data(), m.size()); std::vector<half> kq(size_t(H) * LATENT * a.NP), kv(size_t(H) * a.V * LATENT); std::vector<float> row(a.NP);
    for (int h = 0; h < H; h++) { const float* w = &m[size_t(h) * R * LATENT]; for (int r = 0; r < LATENT; r++) { for (int i = 0; i < a.NP; i++) row[i] = w[size_t(i) * LATENT + r]; ink::half_pack(row.data(), r, a.NP, &kq[size_t(h) * LATENT * a.NP]); } for (int r = 0; r < a.V; r++) ink::half_pack(w + size_t(a.NP + r) * LATENT, r, LATENT, &kv[size_t(h) * a.V * LATENT]); }
    return {up(kq), up(kv)}; }
template <int BITS, bool LING> static Got compressed(int upto, int n, const Mla& a) {
    auto& q = *Q; constexpr int H = 32, NP = LING ? ling::NOPE : hy4::NOPE, V = LING ? ling::D : hy4::HD; const int rows = (upto + 15) / 16 * 16 + 32; const float base = 9.2f; const hy4::At at{a.places, LING ? 0 : 1}; half* c = dev<half>(size_t(rows) * mla_bytes(BITS) / 2); auto [kq, kv] = matrices(a, BITS != 16);
    for (int p = 0; p < upto; p += 16) hy4::keep<BITS>(q, 16, p, rows, a.x[0] + size_t(p % 2048) * hy4::ROW, a.x[1], base, at, c); const int p0 = upto - n;
    half *no = dev<half>(size_t(16) * H * NP), *as = dev<half>(size_t(16) * H * hy4::ROW), *bl = dev<half>(size_t(16) * H * hy4::LATENT); float* ao = dev<float>(size_t(16) * H * V); hy4::split<NP>(q, n, H, p0, a.x[2], base, at, no, as); if (n == 1) hy4::question<4, NP>(q, n, H, kq, no, as); else hy4::question<2, NP>(q, n, H, kq, no, as); Got g;
    if constexpr (LING) { const int R = (upto + 15) / 16 * 16, W = n == 1 ? std::clamp(R / 256, 1, 16) : 1; float* s = dev<float>(size_t(n) * H * R); half* w = dev<half>(size_t(n) * H * R); ling::weigh<BITS>(q, n, R, n == 1 ? std::max(1, R / 64) : 4, p0, as, c, s); if (W > 1) { ling::softmax<16>(q, n, R, W, s, w); ling::blend<16, BITS>(q, n, R, W, w, c, bl); } else { ling::softmax<1>(q, n, R, 1, s, w); ling::blend<1, BITS>(q, n, R, 1, w, c, bl); } g.scores = down(s, size_t(n) * H * R); }
    else { const int G = std::min(hy4::GROUPS, ((upto - 1) / 4 + 4) / 4 * 4); int* list = dev<int>(size_t(n) * G); hy4::near_groups(q, n, G, p0, G * 4 - 3, list); float *s = dev<float>(size_t(n) * H * G * 4), *sink = up(std::vector<float>(H, -1.0f)); half* w = dev<half>(size_t(n) * H * G * 4); hy4::weigh<BITS>(q, n, H, G, n == 1 ? 16 : 1, p0, 1 << 30, rows, as, list, c, s); hy4::softmax(q, n, H, G, s, sink, w); if (n == 1) hy4::blend<1, BITS>(q, n, H, G, rows, w, list, c, bl); else hy4::blend<4, BITS>(q, n, H, G, rows, w, list, c, bl); g.scores = down(s, size_t(n) * H * G * 4); }
    if (n == 1) hy4::values<2, V>(q, n, H, kv, bl, ao); else hy4::values<8, V>(q, n, H, kv, bl, ao); g.answers = down(ao, size_t(n) * H * V); return g; }
template <bool LING> static void compressed(int upto, int n) {
    printf("%s, %d tokens, the last %d ask\n", LING ? "Ling" : "Hy4", upto, n); constexpr int H = 32, NP = LING ? ling::NOPE : hy4::NOPE, V = LING ? ling::D : hy4::HD; std::vector<int> places(size_t(upto + 64) * 3); for (size_t i = 0; i < places.size(); i++) places[i] = int(i / 3);
    Mla a{{noise(size_t(2048) * hy4::ROW), up(std::vector<float>(hy4::LATENT, 1.0f)), noise(size_t(n) * H * (NP + hy4::ROPE), 0.5f)}, numbers(size_t(H) * (NP + V) * hy4::LATENT, 0.04f), up(places), V, NP}; auto g = compressed<16, LING>(upto, n, a);
    auto look = [&](const char* name, const Got& b, double s, double v) { near_to(std::string(name) + ", scores", g.scores, b.scores, s); near_to(std::string(name) + ", answers", g.answers, b.answers, v); }; look("tq4", compressed<4, LING>(upto, n, a), 0.13, 0.2); look("tq3", compressed<3, LING>(upto, n, a), 0.24, 0.35); look("tq2", compressed<2, LING>(upto, n, a), 0.42, 0.6); clear(); }

// ---- Muse: 32 heads on 2 keys and values of 128, a layer that sees everything.
template <int BITS> static Got muse_(int upto, int n, const std::vector<float*>& x) {
    using namespace muse; auto& q = *Q; const size_t rows = size_t(upto + 127) / 64 * 64; muse::Cache c{dev<int8_t>(rows * KV * BITS / 8), dev<int8_t>(rows * KV * BITS / 8), dev<half>(rows * KVH), dev<half>(rows * KVH), 0x7FFFFFFF}; muse::Win* win = dev<muse::Win>(1);
    auto place = [&](int pos) { muse::Win h{}; h.pos = pos; q.wait(); q.memcpy(win, &h, sizeof h).wait(); }; for (int p = 0; p < upto; p += 16) { place(p); const size_t at = size_t(p % 2048); muse::keep<BITS>(q, std::min(16, upto - p), x[0] + at * KV, x[1] + at * KV, x[2], nullptr, 1e-5f, c, win); }
    place(upto - n); int8_t* qi = dev<int8_t>(size_t(n) * QD); float *qs = dev<float>(size_t(n) * H), *ao = dev<float>(size_t(n) * QD); muse::ask<BITS != 8>(q, n, x[3], x[2], nullptr, 1e-5f, qi, qs, win); if (n <= 8) muse::attend<8, BITS>(q, n, 1, false, qi, qs, c, ao, nullptr, win); else muse::attend<1, BITS>(q, n, 1, false, qi, qs, c, ao, nullptr, win);
    if constexpr (BITS != 8) tq_unmix<8>(q, size_t(n) * H, ao); Got g; g.answers = down(ao, size_t(n) * QD); return g; }
static void muse_(int upto, int n) {
    using namespace muse; printf("Muse, %d tokens, the last %d ask\n", upto, n); std::vector<float*> x = {noise(size_t(2048 + 16) * KV), noise(size_t(2048 + 16) * KV), up(std::vector<float>(D, 1.4f)), noise(size_t(n) * QD)};
    // Limits: about 12 % above the largest error over 24 sets of random data (0.214, 0.394, 0.724)
    auto a = muse_<8>(upto, n, x); near_to("tq4, answers", a.answers, muse_<4>(upto, n, x).answers, 0.24); near_to("tq3, answers", a.answers, muse_<3>(upto, n, x).answers, 0.44); near_to("tq2, answers", a.answers, muse_<2>(upto, n, x).answers, 0.81); clear(); }

int main() {
    try { sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{}); Q = &q; printf("%s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        for (int upto : {48, 2000, 6000}) for (int n : {1, 16}) { mistral(upto, n); inkling(upto, n); compressed<true>(upto, n); compressed<false>(upto, n); muse_(upto, n); }
    } catch (std::exception& e) { printf("failed: %s\n", e.what()); return 2; }
    printf("%d checks, %d wrong\n", done, bad); return bad ? 1 : 0;
}
