// RotQuant for Inkling's visits without a window (rotquant.hpp): what turns its cache rows and questions into the shape that the packed cache takes, and joins both answers.
// Two of its 8 key heads of 128 numbers make one of 256 there. The heads that ask are in the same order; each asks with zeros in the half that is not its own.
// Beyond 1,024 tokens Inkling's position table adds nothing, and packed tokens are always farther away than that, so no position goes into the code.
#pragma once
#include "kernels_inkling.hpp"
#include "rotquant.hpp"

namespace b4a::ink {
using Far = rot::Cache<KVH / 2, H>; static_assert(2 * D == rot::D);
constexpr int PLAIN = 1024;  // rows turned at a time
// n rows from position `at` on, as plain rows from 0 on, and back.
inline void to_plain(sycl::queue& q, Cache c, int at, int n, KvHalf k, KvHalf v) {
    int8_t *kd = k.d[0], *vd = v.d[0]; half *ks = k.s[0], *vs = v.s[0];
    q.parallel_for(sycl::range<1>(size_t(n) * KV), [=](sycl::id<1> id) { const size_t p = id[0] / KV; const int h = int(id[0] % KV) / D, i = int(id[0] % D); const size_t r = size_t((at + int(p)) & c.mask);
        kd[id[0]] = c.k[((r / 8) * KVH + h) * 1024 + i / 4 * 32 + r % 8 * 4 + i % 4]; vd[id[0]] = c.v[((r / 16) * KVH + h) * 2048 + i * 16 + r % 16]; if (i < 2) { ks[(p * KVH + h) * 2 + i] = c.ks[r * KVH + h]; vs[(p * KVH + h) * 2 + i] = c.vs[r * KVH + h]; } });
}
inline void from_plain(sycl::queue& q, Cache c, int at, int n, KvHalf k, KvHalf v) {
    const int8_t *kd = k.d[0], *vd = v.d[0]; const half *ks = k.s[0], *vs = v.s[0];
    q.parallel_for(sycl::range<1>(size_t(n) * KV), [=](sycl::id<1> id) { const size_t p = id[0] / KV; const int h = int(id[0] % KV) / D, i = int(id[0] % D); const size_t r = size_t((at + int(p)) & c.mask), s = (p * KVH + h) * 2;
        const half km = half(sycl::fmax(float(ks[s]), float(ks[s + 1]))), vm = half(sycl::fmax(float(vs[s]), float(vs[s + 1]))); auto again = [&](int8_t x, half from, half to) { return float(to) > 0 ? int8_t(sycl::rint(float(x) * float(from) / float(to))) : int8_t(0); };
        c.k[((r / 8) * KVH + h) * 1024 + i / 4 * 32 + r % 8 * 4 + i % 4] = again(kd[id[0]], ks[s + i / 64], km); c.v[((r / 16) * KVH + h) * 2048 + i * 16 + r % 16] = again(vd[id[0]], vs[s + i / 64], vm); if (!i) { c.ks[r * KVH + h] = km; c.vs[r * KVH + h] = vm; } });
}
// n tokens' answers from the near rows (out, with near_top and near_sum as attend tells them) and what the packed tokens add. l: the packed cache's layer. Can be recorded.
inline void join(sycl::queue& q, Far& store, int l, int n, const int8_t* qi, const float* qs, float* out) {
    for (int t0 = 0; t0 < n; t0 += store.at_once()) { const int T = std::min(store.at_once(), n - t0); int8_t* a = store.row_q; float* b = store.row_s; const float *nt = store.near_top + size_t(t0) * H, *ns = store.near_sum + size_t(t0) * H, *ft = store.top, *fs = store.sum, *fv = store.val; float* o = out + size_t(t0) * QD;
        q.parallel_for(sycl::range<1>(size_t(T) * H * 2 * D), [=](sycl::id<1> id) { const size_t row = id[0] / (2 * D); const int j = int(id[0] % (2 * D)), i = j % D, h = int(row % H), t = t0 + int(row / H); const size_t at = size_t(t / 8) * H + h; a[id[0]] = h / (H / KVH) % 2 == j / D ? qi[at * 1024 + i / 32 * 256 + t % 8 * 32 + i % 32] : int8_t(0); if (j < 4) b[row * 4 + j] = qs[at * 8 + t % 8] * 16.0f; });
        store.ask(l, a, b, T);
        q.parallel_for(sycl::range<1>(size_t(T) * QD), [=](sycl::id<1> id) { const size_t r = id[0] / D; const int i = int(id[0] % D), h = int(r % H); const float m = sycl::fmax(nt[r], ft[r]), x = sycl::exp(nt[r] - m) * ns[r], y = sycl::exp(ft[r] - m); o[id[0]] = ((x > 0 ? x * o[id[0]] : 0.0f) + y * fv[r * 2 * D + h / (H / KVH) % 2 * D + i]) / (x + y * fs[r]); }); }
}
} // namespace b4a::ink
