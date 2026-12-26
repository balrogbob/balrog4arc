// The feed-forward half of a dense layer on the CPU: y = down(SiLU(gate x) * up x), from matrices that lie in RAM in the card's layout (mixed_format.hpp), so that
// the card can read the same copy. Inputs come rounded as on the card, and the inner ones are rounded the same way, so that it matters little who computes a layer.
#pragma once
#include "cpu_experts.hpp"

namespace b4a::cpu {
struct FfnWeights { const uint8_t *gate, *up, *down; uint32_t t_gate, t_up, t_down; };
inline bool ffn_type(uint32_t t) { return t == 16 || t == 18 || t == 21 || t == 22 || t == 23; }  // formats that gate_rows() reads in the card's layout

template <int E, int FF> class Ffn {
    static_assert(E % 128 == 0 && FF % 128 == 0); static constexpr int ROWS = 128, CHUNK = 2048;
    std::vector<float> g, u, h, d; std::vector<int8_t> q;
    static size_t rows16(uint32_t t, int K) { size_t n = 0; with_mfmt(t, [&]<MFmt F> { n = size_t(K / 256) * m_unit<F>(); }); return n; }
public:
    // x, dx: T inputs in the card's layout, [8 tokens][32 columns][token][32] and a scale for 128 columns, [8 tokens][128 columns][token]. y: [T][E].
    bool run(Pool& pool, const FfnWeights& w, const int8_t* x, const float* dx, int T, float* y) {
        const size_t n = size_t(T); if (g.size() < n * FF) { g.resize(n * FF); u.resize(n * FF); h.resize(n * FF); q.resize(n * FF); d.resize(n * FF / 32); } std::vector<int8_t> in(n * E); std::vector<float> din(n * E / 32), sum(n * std::max(E, FF) / 32, 0.0f); std::atomic<bool> ok{true};
        for (int t = 0; t < T; t++) { const int8_t* a = x + size_t(t / 8) * E * 8 + t % 8 * 32; const float* b = dx + size_t(t / 8) * (E / 16) + t % 8; for (int c = 0; c < E / 32; c++) { std::memcpy(&in[size_t(t) * E + c * 32], a + size_t(c) * 256, 32); din[size_t(t) * (E / 32) + c] = b[c / 4 * 8]; } }
        std::vector<Act> a(n), b(n); for (int t = 0; t < T; t++) { a[t] = {&in[size_t(t) * E], &din[size_t(t) * (E / 32)], &sum[0]}; b[t] = {&q[size_t(t) * FF], &d[size_t(t) * (FF / 32)], &sum[0]}; }
        const size_t cg = rows16(w.t_gate, E), cu = rows16(w.t_up, E), cd = rows16(w.t_down, FF); constexpr int P = FF / ROWS, C = (FF + CHUNK - 1) / CHUNK;
        auto part = [&](uint32_t type, const uint8_t* m, size_t card, int K, int r, const Act* v, float* out, int N) { std::vector<float*> to(n); for (int t = 0; t < T; t++) to[t] = out + size_t(t) * N; if (!gate_rows(type, m, card, K, r, r + ROWS, v, T, to.data())) ok = false; };
        pool.run(2 * P, [&](int j) { const bool up = j >= P; part(up ? w.t_up : w.t_gate, up ? w.up : w.gate, up ? cu : cg, E, j % P * ROWS, a.data(), up ? u.data() : g.data(), FF); });
        pool.run(T * C, [&](int j) { const int c = j % C * CHUNK, k = std::min(CHUNK, FF - c); const size_t o = size_t(j / C) * FF + c; float s[CHUNK / 32]; silu_mul(&g[o], &u[o], &h[o], k); to_int8(&h[o], k, 128, &q[o], &d[o / 32], s); });
        pool.run(E / ROWS, [&](int j) { part(w.t_down, w.down, cd, FF, j * ROWS, b.data(), y, E); });
        return ok;
    }
};
} // namespace b4a::cpu
