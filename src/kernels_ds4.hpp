// The kernels of DeepSeek V4 Flash: four residual streams that are mixed anew for every token, attention with one row per token that is key and value
// at once, compressed rows for what lies further back, and gated experts of 4096 -> 2048 -> 4096.
// The math follows deepseek-ai's inference/model.py; checked against a plain version of it. n: tokens, t: token, h: head.
#pragma once
#include "kernels_nemo.hpp"
#include "kernels_tq.hpp"
namespace b4a::ds4 {
using nemo::put; using nemo::Run;
constexpr int E = 4096, STREAMS = 4, FLAT = STREAMS * E, LAYERS = 43, QL = 1024, QH = 64, HD = 512, IH = 64, ID = 128, LATEST = 128, TOP = 512, RING = 2048, OUTG = 8, GOUT = 1024, FF = 2048, EXPERTS = 144, USED = 6, CO = 24;
constexpr float EPS = 1e-6f, EXPERT_SCALE = 1.5f, CLAMP = 10.0f;
struct Win { int pos, pad[15]; };  // tokens before this pass; recorded kernels read it from memory
inline ActM shift(ActM a, size_t t, int K) { return {a.q + t * K, a.d + t * (K / 128), a.s ? a.s + t * (K / 16) : nullptr}; }  // from token t on, a multiple of 8

// ---- The streams: S[t][4][E]. From all four of a token come 24 numbers: how much of each to read, how much of the result each gets, and how they mix.
struct Hub { const half* fn = nullptr; std::array<float, 24> base{}; std::array<float, 3> scale{}; };  // fn: [24][FLAT]
struct Out { ActM a{}; half* h = nullptr; };
// The mixing matrix is made to add up to 1 along rows and columns by 20 rounds (Sinkhorn). M = 4: only the shares to read, for the end of the model.
// WRITE: first the result of the block before goes into the streams, as in hub_write (Result: where it comes from), and co still holds that block's numbers.
struct Result { const float *u = nullptr, *u2 = nullptr, *y = nullptr, *share = nullptr, *cpu = nullptr; const int* where = nullptr; int T = 1; };  // u, or the experts' results y as in collect; plus u2 and cpu
template <int M, bool WRITE = false> void hub_read(sycl::queue& q, int n, float* S, Hub hub, const float* norm, Out o, float* co, Result made = {}) {
    constexpr int SG = E / 128; q.submit([&](sycl::handler& hd) { sycl::local_accessor<float, 1> m((M + 1) * SG, hd), c(CO, hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * E / 8, E / 8), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); auto grp = it.get_group(); const int b = sg.get_group_linear_id(), ln = sg.get_local_linear_id(), me = it.get_local_linear_id(); const size_t t = it.get_group_linear_id(); float* x = S + t * FLAT; float acc[M] = {}, sq = 0;
        if constexpr (WRITE) { const float* w = co + t * CO; int row[USED]; float part[USED]; if (made.y) _Pragma("unroll") for (int k = 0; k < USED; k++) { int i = k; if (made.where) { i = made.where[t * USED + k]; i = i / 8 * made.T + i % 8; } row[k] = i; part[k] = made.share[t * USED + k]; }
            for (int r = 0; r < 8; r++) { const int at = b * 128 + r * 16; const size_t g = t * E + at; float v[4], z = 0; if (made.y) { _Pragma("unroll") for (int k = 0; k < USED; k++) z += part[k] * blk1(sg, made.y + size_t(row[k]) * E + at); } else z = blk1(sg, made.u + g); if (made.cpu) z += blk1(sg, made.cpu + g); if (made.u2) z += blk1(sg, made.u2 + g);
                _Pragma("unroll") for (int i = 0; i < 4; i++) v[i] = blk1(sg, x + i * E + at); _Pragma("unroll") for (int j = 0; j < 4; j++) put(sg, x + j * E + at, w[4 + j] * z + w[8 + j] * v[0] + w[12 + j] * v[1] + w[16 + j] * v[2] + w[20 + j] * v[3]); }
            sycl::group_barrier(grp); }
        for (int s = 0; s < STREAMS; s++) for (int r = 0; r < 8; r++) { const int at = s * E + b * 128 + r * 16; const float v = blk1(sg, x + at); sq += v * v; _Pragma("unroll") for (int k = 0; k < M; k++) acc[k] += v * float(blk1(sg, hub.fn + k * FLAT + at)); }
        _Pragma("unroll") for (int k = 0; k < M; k++) { const float z = sum_sg(sg, acc[k]); if (!ln) m[k * SG + b] = z; } { const float z = sum_sg(sg, sq); if (!ln) m[M * SG + b] = z; } sycl::group_barrier(grp);
        if (me <= M) { float z = 0; for (int i = 0; i < SG; i++) z += m[me * SG + i]; m[me * SG] = z; } sycl::group_barrier(grp);
        if (!me) { const float f = sycl::rsqrt(m[M * SG] / FLAT + EPS); for (int k = 0; k < 4; k++) c[k] = sigmoid(m[k * SG] * f * hub.scale[0] + hub.base[k]) + 1e-6f;
            if constexpr (M == 24) { float C[16]; for (int k = 0; k < 4; k++) c[4 + k] = 2.0f * sigmoid(m[(4 + k) * SG] * f * hub.scale[1] + hub.base[4 + k]);
                for (int i = 0; i < 4; i++) { float mx = -1e30f, all = 0; for (int j = 0; j < 4; j++) { C[i * 4 + j] = m[(8 + i * 4 + j) * SG] * f * hub.scale[2] + hub.base[8 + i * 4 + j]; mx = sycl::fmax(mx, C[i * 4 + j]); } for (int j = 0; j < 4; j++) all += C[i * 4 + j] = sycl::exp(C[i * 4 + j] - mx); for (int j = 0; j < 4; j++) C[i * 4 + j] = C[i * 4 + j] / all + 1e-6f; }
                for (int k = 0; k < 20; k++) { if (k) for (int i = 0; i < 4; i++) { float z = 1e-6f; for (int j = 0; j < 4; j++) z += C[i * 4 + j]; for (int j = 0; j < 4; j++) C[i * 4 + j] /= z; } for (int j = 0; j < 4; j++) { float z = 1e-6f; for (int i = 0; i < 4; i++) z += C[i * 4 + j]; for (int i = 0; i < 4; i++) C[i * 4 + j] /= z; } }
                for (int i = 0; i < 16; i++) c[8 + i] = C[i]; for (int i = 0; i < CO; i++) co[t * CO + i] = c[i]; } }
        sycl::group_barrier(grp); float v[8], z = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) { const int at = b * 128 + r * 16; v[r] = c[0] * blk1(sg, x + at) + c[1] * blk1(sg, x + E + at) + c[2] * blk1(sg, x + 2 * E + at) + c[3] * blk1(sg, x + 3 * E + at); z += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(grp, z, sycl::plus<float>()) / E + EPS); _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] *= f * blk1(sg, norm + b * 128 + r * 16);
        m_quant<E>(sg, ln, v, t, b, o.a); if (o.h) _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, o.h + t * E + b * 128 + r * 16, half(v[r])); }); });
}
// stream j = its share of the result u (+ u2) + the mix of the old streams.
inline void hub_write(sycl::queue& q, int n, float* S, const float* co, const float* u, const float* u2) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() & ~size_t(15), t = g / E; const int at = int(g % E); float* x = S + t * FLAT + at; const float* c = co + t * CO; float v[4], z = blk1(sg, u + g); if (u2) z += blk1(sg, u2 + g);
        _Pragma("unroll") for (int i = 0; i < 4; i++) v[i] = blk1(sg, x + i * E); _Pragma("unroll") for (int j = 0; j < 4; j++) put(sg, x + j * E, c[4 + j] * z + c[8 + j] * v[0] + c[12 + j] * v[1] + c[16 + j] * v[2] + c[20 + j] * v[3]); });
}

// ---- Positions: the last 64 values of a head turn in pairs of neighbours. An angle is put together from two tables (position % 1024, position / 1024), which
// keeps it exact far out. Table: [2 * 1024][64 cosines, 64 sines], the sine of the first of a pair negated.
constexpr size_t TURNS = size_t(2048) * 128;
inline void turn_table(bool far_, float* o) {  // far_: the layers with compressed rows
    for (int i = 0; i < 32; i++) { double f = std::pow(far_ ? 160000.0 : 10000.0, -2.0 * i / 64); if (far_) { const double r = std::clamp((i - 15) / 10.0, 0.0, 1.0); f = f / 16 * r + f * (1 - r); }
        for (int k = 0; k < 2048; k++) { const double a = f * (k < 1024 ? k : double(k - 1024) * 1024); float* p = o + size_t(k) * 128 + 2 * i; p[0] = p[1] = float(std::cos(a)); p[64] = float(-std::sin(a)); p[65] = float(std::sin(a)); } }
}
inline float turned(const sycl::sub_group& sg, float v, const float* tab, int pos, int r, bool back) {  // r: which 16 of the 64
    const float *a = tab + size_t(pos & 1023) * 128 + r * 16, *b = tab + size_t(1024 + (pos >> 10)) * 128 + r * 16; const float ca = blk1(sg, a), sa = blk1(sg, a + 64), cb = blk1(sg, b), sb = blk1(sg, b + 64), s = sb * ca + cb * sa;
    return v * (ca * cb - sa * sb) + sycl::permute_group_by_xor(sg, v, 1) * (back ? -s : s);
}

// ---- What is kept: k [row][HD] int8 with a scale for each 128 of a row (one for all 512 made the values' rounding the largest error of attention). Rows 0 .. RING - 1: the latest tokens, by position; then one for every 4 or 128 tokens.
// i, is: the same for the index, only of the compressed rows, which are 128 wide.
struct Cache { int8_t *k, *i; float *s, *is; };
// BITS 4, 3 or 2: the compressed rows and the index take that many bits a value (TurboQuant, see kernels_tq.hpp), 64, 48 or 32 bytes for 128. Every 128 values are first mixed by a Walsh-Hadamard transform with
// random signs. That changes no product of two such vectors, so questions and the latest rows, which stay int8, are mixed too, and close() undoes it for the answers.
template <int BITS> constexpr int far_bytes(int K) { static_assert(BITS == 8 || (BITS >= 2 && BITS <= 4)); return K * BITS / 8; }
// weight * RMS norm, turned, as int8.
template <int BITS = 8> inline void near_one(const sycl::sub_group& sg, size_t t, const float* x, const float* norm, const float* tab, const Cache& c, const Win* win) {
        const int p = win->pos + int(t); const size_t row = size_t(p & (RING - 1)); float v[HD / 16], z = 0;
        _Pragma("unroll") for (int r = 0; r < HD / 16; r++) { v[r] = blk1(sg, x + t * HD + r * 16); z += v[r] * v[r]; } const float f = sycl::rsqrt(sum_sg(sg, z) / HD + EPS); _Pragma("unroll") for (int r = 0; r < HD / 16; r++) v[r] *= f * blk1(sg, norm + r * 16);
        _Pragma("unroll") for (int r = 0; r < 4; r++) v[HD / 16 - 4 + r] = turned(sg, v[HD / 16 - 4 + r], tab, p, r, false); if constexpr (BITS < 8) _Pragma("unroll") for (int h = 0; h < 4; h++) tq_mix<8>(sg, v + h * 8, false); _Pragma("unroll") for (int h = 0; h < 4; h++) { float mx = 0; _Pragma("unroll") for (int r = 0; r < 8; r++) mx = sycl::fmax(mx, sycl::fabs(v[h * 8 + r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f;
            _Pragma("unroll") for (int r = 0; r < 8; r++) put(sg, c.k + row * HD + h * 128 + r * 16, int8_t(sycl::rint(v[h * 8 + r] * inv))); if (sg.get_local_linear_id() == 0) c.s[row * 4 + h] = mx * (1.0f / 127.0f); }
}
template <int BITS = 8> void keep_near(sycl::queue& q, int n, const float* x, const float* norm, const float* tab, Cache c, const Win* win) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { near_one<BITS>(it.get_sub_group(), it.get_group_linear_id(), x, norm, tab, c, win); });
}
// R tokens become one row of D values: for every channel a softmax of the gates over the tokens. With R = 4 the group before counts too: its tokens use the
// first D channels, those of the group itself the other D. kv, gate: [t][W]. past: [PAST][kv, gate], by position. The row is written when its last token is read.
template <int R> constexpr int past_rows() { return R == 4 ? 16 : 256; }
struct Squeeze { const float *kv, *gate, *ape, *norm, *past; int8_t* to; float* scale; };
template <int R, int D, int BITS = 8> void compress_one(const sycl::nd_item<1>& it, int t, const Squeeze& z, const float* tab, const Win* win, float* slm) {  // the group may be larger than D: the threads beyond it add nothing. slm: local memory for D values, not for int8
    constexpr int W = R == 4 ? 2 * D : D, SLOTS = R == 4 ? 8 : R, P = past_rows<R>(); const float *kv = z.kv, *gate = z.gate, *ape = z.ape, *norm = z.norm, *past = z.past; int8_t* to = z.to; float* scale = z.scale;
        auto sg = it.get_sub_group(); auto grp = it.get_group(); const int b = sg.get_group_linear_id(), now = win->pos, p = now + t; if ((p + 1) % R) return; const int k = p / R, start = k * R, lead = R == 4 ? 4 : 0;
        auto read = [&](int slot, bool g) { const int j = start - lead + slot, ch = (R == 4 && slot >= 4 ? D : 0) + b * 16; float v = blk1(sg, j >= now ? (g ? gate : kv) + size_t(j - now) * W + ch : past + size_t(j & (P - 1)) * 2 * W + (g ? W : 0) + ch); if (g) v += blk1(sg, ape + (j % R) * W + ch); return v; };
        const bool in = b < D / 16; const int first = k ? 0 : lead; float mx = -1e30f, all = 0, v = 0; if (in) { for (int s = first; s < SLOTS; s++) mx = sycl::fmax(mx, read(s, true)); for (int s = first; s < SLOTS; s++) { const float e = sycl::exp(read(s, true) - mx); all += e; v += e * read(s, false); } v /= all; }
        { const float f = sycl::rsqrt(sycl::reduce_over_group(grp, v * v, sycl::plus<float>()) / D + EPS); if (in) v *= f * blk1(sg, norm + b * 16); } if (in && b >= D / 16 - 4) v = turned(sg, v, tab, start, b - (D / 16 - 4), false);
        if constexpr (BITS < 8) { const int ln = sg.get_local_linear_id(); if (in) slm[b * 16 + ln] = v; sycl::group_barrier(grp); if (b < D / 128) { float w[8]; _Pragma("unroll") for (int j = 0; j < 8; j++) w[j] = slm[b * 128 + j * 16 + ln]; tq_mix<8>(sg, w, false); const float s = store_tq<BITS>(sg, w, to + size_t(k) * far_bytes<BITS>(D) + b * 16 * BITS); if (ln == 0) scale[size_t(k) * (D / 128) + b] = s; } return; }
        for (int h = 0; h < D / 128; h++) { const float top = sycl::reduce_over_group(grp, b / 8 == h ? sycl::fabs(v) : 0.0f, sycl::maximum<float>()); if (b / 8 == h) put(sg, to + size_t(k) * D + b * 16, int8_t(sycl::rint(v * (top > 0 ? 127.0f / top : 0.0f)))); if (it.get_local_linear_id() == 0) scale[k * (D / 128) + h] = top * (1.0f / 127.0f); }
}
template <int R, int D, int BITS = 8> void compress(sycl::queue& q, int n, const float* kv, const float* gate, const float* ape, const float* norm, const float* tab, const float* past, int8_t* to, float* scale, const Win* win) {
    const Squeeze z{kv, gate, ape, norm, past, to, scale}; q.submit([&](sycl::handler& hd) { sycl::local_accessor<float, 1> m(BITS < 8 ? D : 1, hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * D, D), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { compress_one<R, D, BITS>(it, int(it.get_group_linear_id()), z, tab, win, &m[0]); }); });
}
template <int R> void keep_past(sycl::queue& q, int n, int W, const float* kv, const float* gate, float* past, const Win* win) {
    constexpr int P = past_rows<R>(); const int rows = std::min(n, P), from = n - rows; q.parallel_for(sycl::range<1>(size_t(rows) * W), [=](sycl::id<1> i) { const size_t t = from + i / W, c = i % W; float* o = past + size_t((win->pos + int(t)) & (P - 1)) * 2 * W; o[c] = kv[t * W + c]; o[W + c] = gate[t * W + c]; });
}

// ---- Questions, 8 columns together as the matrix unit wants them (see nemo::ask): C heads of K values for each token, turned. weight: a factor for each.
template <int K, int C, bool NORM, int BITS = 8> void ask_one(const sycl::sub_group& sg, int col, const float* x, const float* weight, float gain, const float* tab, int8_t* o, float* scale, const Win* win, int t0) {
    static_assert(C % 8 == 0); const int ln = sg.get_local_linear_id(), p = win->pos + t0 + col / C; constexpr int N = K / 16; float v[N], z = 0, mx = 0;
        _Pragma("unroll") for (int r = 0; r < N; r++) { v[r] = blk1(sg, x + size_t(col) * K + r * 16); z += v[r] * v[r]; } if (NORM) { const float f = sycl::rsqrt(sum_sg(sg, z) / K + EPS); _Pragma("unroll") for (int r = 0; r < N; r++) v[r] *= f; }
        _Pragma("unroll") for (int r = 0; r < 4; r++) v[N - 4 + r] = turned(sg, v[N - 4 + r], tab, p, r, false); if constexpr (BITS < 8) _Pragma("unroll") for (int h = 0; h < N / 8; h++) tq_mix<8>(sg, v + h * 8, false); _Pragma("unroll") for (int r = 0; r < N; r++) mx = sycl::fmax(mx, sycl::fabs(v[r])); mx = sycl::reduce_over_group(sg, mx, sycl::maximum<float>()); const float inv = mx > 0 ? 127.0f / mx : 0.0f; int8_t* to = o + size_t(col / 8) * K * 8 + col % 8 * 4;
        _Pragma("unroll") for (int r = 0; r < N; r++) { const int d = r * 16 + ln; to[d / 32 * 256 + d % 32 / 4 * 32 + d % 4] = int8_t(sycl::rint(v[r] * inv)); } if (ln == 0) scale[col] = mx * (gain / 127.0f) * (weight ? weight[col] : 1.0f);
}
template <int K, int C, bool NORM, int BITS = 8> void ask(sycl::queue& q, int n, const float* x, const float* weight, float gain, const float* tab, int8_t* o, float* scale, const Win* win, int t0) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * C * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { ask_one<K, C, NORM, BITS>(it.get_sub_group(), int(it.get_group_linear_id()), x, weight, gain, tab, o, scale, win, t0); });
}
// Which rows a token looks at, N for each: itself and the 127 before it, then compressed ones. -1: none. Here all rows of 128 tokens that are complete.
inline void latest(sycl::queue& q, int n, int N, int* ids, const Win* win, int t0) {
    q.parallel_for(sycl::range<1>(size_t(n) * N), [=](sycl::id<1> id) { const int t = int(id / N), i = int(id % N), p = win->pos + t0 + t; ids[id] = i < LATEST ? (p >= i ? (p - i) & (RING - 1) : -1) : i - LATEST < (p + 1) / 128 ? RING + i - LATEST : -1; });
}
// The index: for every row of 4 tokens the sum over 64 heads of weight * max(0, question . key). out: [t][stride]. Not needed while all rows can be looked at.
template <int BITS = 8> void score(sycl::queue& q, int n, int stride, const int8_t* qi, const float* qs, Cache c, float* out, const Win* win, int t0) {
    constexpr int CELLS = 128; const int B = (stride + CELLS - 1) / CELLS; launch_esimd<1, 64>(q, size_t(n) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(); const int t = int(id % n), b = int(id / n); es::properties a4{es::alignment<4>};
        es::simd<int, 1> w = es::block_load<int, 1>(&win->pos, a4); const int all = (int(w[0]) + t0 + n) / 4; if (all <= TOP || b * CELLS >= all) return;
        for (int at = b * CELLS; at < std::min(all, (b + 1) * CELLS); at += 8) { es::simd<uint32_t, 256> rows; if constexpr (BITS < 8) rows = open_tq<BITS, 8>(ld<32 * BITS>(c.i + size_t(at) * far_bytes<BITS>(ID))); else rows = ld<256>(c.i + size_t(at) * ID); F8 sum = 0.0f;
            for (int g = 0; g < IH / 8; g++) { es::simd<int, 64> acc = 0; F8 sc = es::block_load<float, 8>(qs + (size_t(t) * (IH / 8) + g) * 8, a4); es::simd<uint32_t, 256> qv = ld<256>(qi + (size_t(t) * (IH / 8) + g) * ID * 8);
#pragma unroll
                for (int part = 0; part < ID / 32; part++) { es::simd<uint32_t, 64> x, y = qv.template select<64, 1>(part * 64);
#pragma unroll
                    for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) = rows.template select<8, 1>(r * 32 + part * 8);
                    acc = es::xmx::dpas<8, 8, int>(acc, es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
#pragma unroll
                for (int h = 0; h < 8; h++) { es::simd<int, 8> z = acc.template select<8, 8>(h); sum += es::convert<float>(es::simd<int, 8>(es::max(z, es::simd<int, 8>(0)))) * float(sc[h]); } }
            es::block_store<float, 8>(out + size_t(t) * stride + at, F8(sum * es::block_load<float, 8>(c.is + at, a4)), a4); } });
}
// The TOP best rows of each token, by counting on the bits of the score: see nemo::choose. ids: [t][N], from place LATEST on.
inline void choose(sycl::queue& q, int n, int stride, int N, const float* sc, int* ids, const Win* win, int t0) {
    constexpr int WG = 1024, BINS = 2048; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> bin(BINS, hd); hd.parallel_for(sycl::nd_range<1>(size_t(n) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); auto grp = it.get_group(); const int me = it.get_local_linear_id(), sub = sg.get_group_linear_id(), t = int(it.get_group_linear_id()), first = win->pos + t0, m = (first + t + 1) / 4; int* to = ids + size_t(t) * N + LATEST;
        if ((first + n) / 4 <= TOP) { if (me < TOP) to[me] = me < m ? RING + me : -1; return; } const float* row = sc + size_t(t) * stride;
        auto key = [=](int i) { const uint32_t f = sycl::bit_cast<uint32_t>(blk1(sg, row + i + sub * 16) + 0.0f); return f >> 31 ? ~f : f | 0x80000000u; }; uint32_t prefix = 0; int need = std::min(TOP, m), above = 0;
        for (int round = 0; round < 3; round++) { const int shift = round == 0 ? 21 : round == 1 ? 10 : 0, bins = round == 2 ? 1024 : 2048, done = round == 0 ? 32 : round == 1 ? 21 : 10;
            for (int i = me; i < BINS; i += WG) bin[i] = 0; sycl::group_barrier(grp);
            for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m && (done == 32 || k >> done == prefix)) sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(bin[(k >> shift) & (bins - 1)]).fetch_add(1); }
            sycl::group_barrier(grp); int at = 0, more = 0, have = above;
            for (int hi = bins - 1; hi >= 0; hi -= WG) { const int c = bin[hi - me], before = have + sycl::exclusive_scan_over_group(grp, c, sycl::plus<int>()); const bool hit = before < need && before + c >= need; at += hit ? hi - me : 0; more += hit ? before : 0; have += sycl::reduce_over_group(grp, c, sycl::plus<int>()); }
            at = sycl::reduce_over_group(grp, at, sycl::plus<int>()); above = sycl::reduce_over_group(grp, more, sycl::plus<int>()); prefix = round == 0 ? uint32_t(at) : prefix << (round == 1 ? 11 : 10) | uint32_t(at); }
        int more = 0, same = 0; for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { more += k > prefix; same += k == prefix; } }
        int a = sycl::exclusive_scan_over_group(grp, more, sycl::plus<int>()), b = above + sycl::exclusive_scan_over_group(grp, same, sycl::plus<int>()); for (int i = 0; i < m; i += WG) { const uint32_t k = key(i); if (i + me < m) { if (k > prefix) to[a++] = RING + i + me; else if (k == prefix) { if (b < need) to[b] = RING + i + me; b++; } } }
        if (me >= need && me < TOP) to[me] = -1; }); });
}
// question . key for the chosen rows. A thread: one token, 8 heads, CELLS rows. w: [t][head][N].
template <int CELLS, int BITS = 8> void weigh(sycl::queue& q, int n, int N, const int8_t* qi, const float* qs, const int* ids, Cache c, float* w) {
    const int B = N / CELLS; launch_esimd<1, 64>(q, size_t(n) * (QH / 8) * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), group = id / B, t = group / (QH / 8); const int g = int(group % (QH / 8)), b = int(id % B); es::properties a4{es::alignment<4>}; F8 sc = es::block_load<float, 8>(qs + group * 8, a4);
        for (int at = b * CELLS; at < (b + 1) * CELLS; at += 8) { es::simd<int, 8> id8 = es::block_load<int, 8>(ids + t * N + at, a4); es::simd<float, 64> sum = 0.0f; es::simd<float, 32> ks = 0.0f;
            if (int(id8[0]) >= 0) {
#pragma unroll
                for (int r = 0; r < 8; r++) if (const int i = id8[r]; i >= 0) ks.template select<4, 1>(r * 4) = es::block_load<float, 4>(c.s + size_t(i) * 4, a4);
#pragma unroll
                for (int h = 0; h < HD / 128; h++) { constexpr int B = BITS < 8 ? BITS : 4; es::simd<int, 64> acc = 0; es::simd<uint32_t, 256> rows = 0u;
                    if (BITS < 8 && at >= LATEST) {  // four rows at a time: eight need more registers than there are
#pragma unroll
                        for (int f = 0; f < 8; f += 4) { es::simd<uint32_t, 16 * B> raw = 0u;
#pragma unroll
                            for (int r = 0; r < 4; r++) if (const int i = id8[f + r]; i >= 0) raw.template select<4 * B, 1>(r * 4 * B) = ld<4 * B>(c.k + size_t(RING) * HD + size_t(i - RING) * (HD * B / 8) + h * 16 * B);
                            rows.template select<128, 1>(f * 32) = open_tq<B, 4>(raw); }
                    } else {
#pragma unroll
                        for (int r = 0; r < 8; r++) if (const int i = id8[r]; i >= 0) rows.template select<32, 1>(r * 32) = ld<32>(c.k + size_t(i) * HD + h * 128); }
#pragma unroll
                    for (int part = 0; part < 4; part++) { es::simd<uint32_t, 64> x, y = ld<64>(qi + group * HD * 8 + (h * 4 + part) * 256);
#pragma unroll
                        for (int r = 0; r < 8; r++) x.template select<8, 1>(r * 8) = rows.template select<8, 1>(r * 32 + part * 8);
                        acc = es::xmx::dpas<8, 8, int>(acc, es::simd<int8_t, 256>(y.template bit_cast_view<int8_t>()), es::simd<int8_t, 256>(x.template bit_cast_view<int8_t>())); }
                    es::simd<float, 64> f; F8 of = ks.template select<8, 4>(h);
#pragma unroll
                    for (int r = 0; r < 8; r++) f.template select<8, 1>(r * 8) = float(of[r]);
                    sum += es::convert<float>(acc) * f; } }
#pragma unroll
            for (int h = 0; h < 8; h++) { F8 v = F8(sum.template select<8, 8>(h)) * float(sc[h]); v.merge(F8(-1e30f), id8 < 0); es::block_store<float, 8>(w + ((t * QH + g * 8 + h) * N + at), v, a4); } } });
}
// Softmax over the chosen rows and one more score that has no row behind it (sinks), and the rows weighted by it. Z threads share a token's 4 heads and 128 channels.
template <int Z, int BITS = 8> void blend(sycl::queue& q, int n, int N, const float* w, const int* ids, Cache c, const float* sinks, float* out) {
    constexpr int LOT = 4 * (128 + 2) * 4, HG = QH / 4, CP = HD / 128; static_assert(Z >= 4 && Z * LOT <= kMaxSlm); launch_esimd<Z, Z * LOT>(q, size_t(n) * HG * CP, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<Z * LOT>(); const int z = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()), hs = g % (HG * CP) / CP * 4, part = g % CP; const size_t t = g / (HG * CP); es::properties a4{es::alignment<4>};
        es::simd<float, 4> top = -1e30f, sum = 0.0f, sink = es::block_load<float, 4>(sinks + hs, a4); es::simd<float, 512> acc = 0.0f; const int* mine = ids + t * N; if (z == 0) top = sink;
        for (int i = z * 8; i < N; i += Z * 8) {
#pragma unroll
            for (int h = 0; h < 4; h++) { F8 v = es::block_load<float, 8>(w + (t * QH + hs + h) * N + i, a4); top[h] = std::max(float(top[h]), float(es::hmax<float>(v))); } }
        if (z == 0) {
#pragma unroll
            for (int h = 0; h < 4; h++) { es::simd<float, 1> e = es::exp(es::simd<float, 1>(std::max(float(sink[h]) - float(top[h]), -60.0f))); sum[h] = float(e[0]); } }
        for (int i = z * 8; i < N; i += Z * 8) { es::simd<int, 8> id8 = es::block_load<int, 8>(mine + i, a4); if (int(id8[0]) < 0) continue; es::simd<float, 32> p;
#pragma unroll
            for (int h = 0; h < 4; h++) { F8 v = es::block_load<float, 8>(w + (t * QH + hs + h) * N + i, a4); v = es::exp(F8(es::max(F8(v - float(top[h])), F8(-60.0f)))); v.merge(F8(0.0f), id8 < 0); p.template select<8, 1>(h * 8) = v; sum[h] += es::reduce<float>(v, std::plus<>()); }
            for (int r = 0; r < 8; r++) { const int at = id8[r]; if (at < 0) break; es::simd<float, 1> s = es::block_load<float, 1>(c.s + size_t(at) * 4 + part, a4); es::simd<uint32_t, 32> raw; if (BITS < 8 && i >= LATEST) { constexpr int B = BITS < 8 ? BITS : 4; raw = open_tq<B, 1>(ld<4 * B>(c.k + size_t(RING) * HD + size_t(at - RING) * (HD * B / 8) + part * 16 * B)); } else raw = ld<32>(c.k + size_t(at) * HD + part * 128); es::simd<float, 128> v = es::convert<float>(es::simd<int8_t, 128>(raw.template bit_cast_view<int8_t>()));
#pragma unroll
                for (int h = 0; h < 4; h++) acc.template select<128, 1>(h * 128) += v * (float(p[h * 8 + r]) * float(s[0])); } }
        const int at = z * LOT; es::slm_block_store<float, 4>(at, top); es::slm_block_store<float, 4>(at + 16, sum);
#pragma unroll
        for (int i = 0; i < 8; i++) es::slm_block_store<float, 64>(at + 32 + i * 256, es::simd<float, 64>(acc.template select<64, 1>(i * 64)));
        es::barrier(); if (z >= 4) return;  // one thread per head puts the parts together
        float best = -1e30f, all = 0; es::simd<float, 128> o = 0.0f; for (int k = 0; k < Z; k++) { es::simd<float, 4> m = es::slm_block_load<float, 4>(k * LOT); best = std::max(best, float(m[z])); }
        for (int k = 0; k < Z; k++) { es::simd<float, 4> m = es::slm_block_load<float, 4>(k * LOT), s = es::slm_block_load<float, 4>(k * LOT + 16); es::simd<float, 1> f = es::exp(es::simd<float, 1>(std::max(float(m[z]) - best, -60.0f))); all += float(s[z]) * float(f[0]);
            es::simd<float, 128> v; v.template select<64, 1>(0) = es::slm_block_load<float, 64>(k * LOT + 32 + z * 512); v.template select<64, 1>(64) = es::slm_block_load<float, 64>(k * LOT + 32 + z * 512 + 256); o += v * float(f[0]); }
        o *= 1.0f / all; float* to = out + (t * QH + hs + z) * HD + part * 128; es::block_store<float, 64>(to, es::simd<float, 64>(o.template select<64, 1>(0)), a4); es::block_store<float, 64>(to + 64, es::simd<float, 64>(o.template select<64, 1>(64)), a4); });
}
// The answers turned back, as input for the 8 output matrices of 8 heads each. Row [matrix * P + t] of o.
template <int BITS = 8> void close(sycl::queue& q, int n, int P, const float* x, const float* tab, ActM o, const Win* win, int t0) {
    constexpr int B = E / 128; q.parallel_for(sycl::nd_range<1>(size_t(n) * OUTG * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), t = id / (OUTG * B); const int g = int(id / B % OUTG), b = int(id % B), p = win->pos + t0 + int(t); float v[8];
        _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = blk1(sg, x + id * 128 + r * 16); if constexpr (BITS < 8) tq_mix<8>(sg, v, true); if (b % 4 == 3) _Pragma("unroll") for (int r = 0; r < 4; r++) v[4 + r] = turned(sg, v[4 + r], tab, p, r, true); m_quant<E>(sg, int(sg.get_local_linear_id()), v, size_t(g) * P + t, b, o); });
}
// Those 8 matrices in one launch, for T <= 8 tokens, with P = 8. y: [t][8 * GOUT].
template <MFmt F, int T> void grouped_mv(sycl::queue& q, const uint8_t* w, ActM x, float* y) {
    constexpr int Q = 8, C = E / 256 / Q, R = OUTG * GOUT / 16; static_assert(m_table<F>() == 0); launch_esimd<Q, Q * 64 * T>(q, R, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<Q * 64 * T>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()); const size_t part = size_t(g / (GOUT / 16)); es::simd<float, 16 * T> acc = 0.0f;
        m_product<F, T, 1>(nullptr, w + size_t(g) * (E / 256) * m_unit<F>(), x.q + part * E * 8, x.d + part * (E / 16), x.s + part * (E / 2), size_t(E), me * C, (me + 1) * C, acc); es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T);
#pragma unroll
        for (int t = 0; t < T; t++) es::block_store<float, 16>(y + size_t(t) * OUTG * GOUT + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), es::properties{es::alignment<4>}); });
}

// ---- Experts.
// Picks 6 of 144 by sqrt(softplus(score)) + bias, or by a table [token id][6]. Their shares are the plain values, made to add up to 1.5.
inline void route(sycl::queue& q, int n, const float* sc, const float* bias, const int* fixed, const int* tokens, int* ids, float* share, uint32_t* uses = nullptr) {  // uses: counts what is chosen, for a single token
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t t = it.get_group_linear_id(); constexpr int R = EXPERTS / 16; float v[R], got[USED], all = 0; int id[USED];
        auto value = [](float x) { return sycl::sqrt(sycl::fmax(x, 0.0f) + sycl::log1p(sycl::exp(-sycl::fabs(x)))); }; if (!fixed) for (int r = 0; r < R; r++) v[r] = value(blk1(sg, sc + t * EXPERTS + r * 16)) + blk1(sg, bias + r * 16);
        for (int k = 0; k < USED; k++) { int best; if (fixed) best = fixed[size_t(tokens[t]) * USED + k]; else { float m = -1e30f; int at = 0; for (int r = 0; r < R; r++) if (v[r] > m) { m = v[r]; at = r; } const float top = sycl::reduce_over_group(sg, m, sycl::maximum<float>()); best = sycl::reduce_over_group(sg, m == top ? at * 16 + ln : 1 << 20, sycl::minimum<int>()); if (best % 16 == ln) v[best / 16] = -1e30f; }
            id[k] = best; got[k] = value(sc[t * EXPERTS + best]); all += got[k]; }
        if (ln < USED) { ids[t * USED + ln] = id[ln]; share[t * USED + ln] = got[ln] / all * EXPERT_SCALE; if (uses) uses[id[ln]] += 1; } });
}
struct Jobs { int *expert, *token, *where, *rank; };  // as in kernels_nemo.hpp
inline int max_jobs(int n) { return n == 1 ? USED : std::min(n * USED, n * USED / 8 + EXPERTS); }
inline void make_jobs(sycl::queue& q, int n, const int* ids, Jobs o, uint32_t* uses) {
    const int J = max_jobs(n), N = n * USED; q.submit([&](sycl::handler& hd) { sycl::local_accessor<int, 1> count(EXPERTS, hd), start(EXPERTS, hd); hd.parallel_for(sycl::nd_range<1>(EXPERTS, EXPERTS), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const int me = it.get_local_linear_id(); count[me] = 0; sycl::group_barrier(it.get_group());
        for (int i = me; i < N; i += EXPERTS) o.rank[i] = sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space>(count[ids[i]]).fetch_add(1);
        sycl::group_barrier(it.get_group()); if (me == 0) { int at = 0; for (int e = 0; e < EXPERTS; e++) { start[e] = at; at += (count[e] + 7) / 8; } } sycl::group_barrier(it.get_group()); const int c = count[me]; uses[me] += uint32_t(c);
        for (int i = 0; i < (c + 7) / 8; i++) o.expert[start[me] + i] = me; for (int i = c; i < (c + 7) / 8 * 8; i++) o.token[start[me] * 8 + i] = -1;
        const int total = start[EXPERTS - 1] + (count[EXPERTS - 1] + 7) / 8; for (int i = total + me; i < J; i += EXPERTS) o.expert[i] = -1; for (int i = total * 8 + me; i < J * 8; i += EXPERTS) o.token[i] = -1;
        for (int i = me; i < N; i += EXPERTS) { const int row = start[ids[i]] * 8 + o.rank[i]; o.token[row] = i / USED; o.where[i] = row; } }); });
}
inline void count_uses(sycl::queue& q, const int* ids, uint32_t* uses) { q.parallel_for(sycl::range<1>(USED), [=](sycl::id<1> i) { uses[ids[i]] += 1; }); }
inline void gather(sycl::queue& q, int n, Jobs o, ActM x, int8_t* xj, float* dj) {
    constexpr int B = E / 256; q.parallel_for(sycl::nd_range<1>(size_t(max_jobs(n)) * B, 1), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { const size_t id = it.get_global_linear_id(), j = id / B; const int u = int(id % B); es::properties a4{es::alignment<4>}; es::simd<int, 1> ex = es::block_load<int, 1>(o.expert + j, a4); if (int(ex[0]) < 0) return;
        es::simd<int, 8> tk = es::block_load<int, 8>(o.token + j * 8, a4); es::simd<uint32_t, 512> b = 0u; es::simd<float, 16> dv = 0.0f;
#pragma unroll
        for (int t = 0; t < 8; t++) if (const int s = tk[t]; s >= 0) {
#pragma unroll
            for (int p = 0; p < 8; p++) b.template select<8, 1>(p * 64 + t * 8) = ld<8>(x.q + size_t(s / 8) * E * 8 + size_t(u * 8 + p) * 256 + s % 8 * 32);
#pragma unroll
            for (int h = 0; h < 2; h++) dv.template select<1, 1>(h * 8 + t) = es::block_load<float, 1>(x.d + size_t(s / 8) * (E / 16) + (u * 2 + h) * 8 + s % 8, a4); }
#pragma unroll
        for (int p = 0; p < 8; p++) es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(xj + j * E * 8 + (u * 8 + p) * 256), es::simd<uint32_t, 64>(b.template select<64, 1>(p * 64)), a4);
        es::block_store<float, 16>(dj + j * (E / 16) + u * 16, dv, a4); });
}
// An expert: [gate][up][down], packed as in mixed_format.hpp.
constexpr MFmt GU = MFmt::IQ2_XXS, DN = MFmt::Q2_K; constexpr size_t GMAT = m_bytes<GU>(FF, E), BLOB = 2 * GMAT + m_bytes<DN>(E, FF);
template <MFmt F> void pack_mat(const uint8_t* in, int N, int K, uint8_t* out) { for (int r = 0; r < N; r++) for (int u = 0; u < K / 256; u++, in += MTr<F>::src) m_pack<F>(in, out + (size_t(r / 16) * (K / 256) + u) * m_unit<F>(), r % 16); }
// One matrix (N x K) for each job of a run, as nemo::expert_mat. off: where in the expert it begins.
template <MFmt F, int N, int K, int T, int Q, int G> void expert_mat(sycl::queue& q, Run r, size_t off, ActM x, bool shared, bool in_place, float* y, bool out_place, const void* tab) {
    static_assert(Q == 1 || G == 1); constexpr int R = N / 16 / G, U = K / 256, C = U / Q; static_assert(U % Q == 0 && N / 16 % G == 0); launch_esimd<Q, Q * 64 * T>(q, size_t(r.jobs) * R, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { if constexpr (Q > 1) es::slm_init<Q * 64 * T>(); es::properties a4{es::alignment<4>};
        const int me = int(it.get_local_linear_id()), id = int(it.get_group_linear_id()), at = id / R; int j = at; if (r.list) { es::simd<int, 1> l = es::block_load<int, 1>(r.list + at, a4); j = l[0]; } es::simd<int, 1> ex = es::block_load<int, 1>(r.expert + j, a4); const int e = ex[0]; if (e < 0) return; es::simd<uint64_t, 1> tp = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(r.table + e), es::properties{es::alignment<8>});
        const size_t in = shared ? 0 : in_place ? at : j, to = out_place ? at : j;
        if (uint64_t(tp[0]) == 0) {  // not in VRAM: the CPU computes this one, and here it counts as nothing
            if (!out_place && !me) for (int g = id % R * G; g < (id % R + 1) * G; g++)
#pragma unroll
                for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (to * T + t) * N + g * 16, es::simd<float, 16>(0.0f), a4);
            return; }
        const uint8_t* w = reinterpret_cast<const uint8_t*>(uint64_t(tp[0])) + off;
        for (int g = id % R * G; g < (id % R + 1) * G; g++) { es::simd<float, 16 * T> acc = 0.0f; m_product<F, T, 1, false>(tab, w + size_t(g) * U * m_unit<F>(), x.q + in * K * 8, x.d + in * (K / 16), x.s + in * (K / 2), size_t(K), me * C, (me + 1) * C, acc);
            if constexpr (Q > 1) { es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T); }
#pragma unroll
            for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (to * T + t) * N + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), a4); } });
}
inline float act(float g, float u) { return silu(sycl::fmin(g, CLAMP)) * sycl::clamp(u, -CLAMP, CLAMP); }
// gate and up become the input of down, in groups of 8 tokens, one job each. By place in the list.
inline void expert_act(sycl::queue& q, Run r, int T, const int* token, const float* g, const float* u, ActM o) {
    constexpr int B = FF / 128; q.parallel_for(sycl::nd_range<1>(size_t(r.jobs) * T * B * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t id = it.get_group_linear_id(), row = id / B, at = row / T; const int b = int(id % B), t = int(row % T), j = r.list ? r.list[at] : int(at); if (r.expert[j] < 0) return; const bool real = T == 1 || token[j * 8 + t] >= 0;
        float v[8]; _Pragma("unroll") for (int k = 0; k < 8; k++) v[k] = real ? act(blk1(sg, g + id * 128 + k * 16), blk1(sg, u + id * 128 + k * 16)) : 0.0f; m_quant<FF>(sg, sg.get_local_linear_id(), v, at * 8 + t, b, o); });
}
// Every token's 6 results, weighted and added. where = null: a single token, whose results are the rows in order. T: rows per job.
inline void collect(sycl::queue& q, int n, int T, const float* y, const int* where, const float* share, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E, 64), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const size_t g = it.get_global_linear_id() & ~size_t(15), t = g / E; float v = 0; _Pragma("unroll") for (int k = 0; k < USED; k++) { int row = k; if (where) { row = where[t * USED + k]; row = row / 8 * T + row % 8; } v += share[t * USED + k] * blk1(sg, y + size_t(row) * E + g % E); } put(sg, out + g, v); });
}
// ---- For passes of a few tokens: kernels that do not need each other's results share a launch. Each launch alone keeps the card busy only for a moment, and the next one waits for its last thread.
// Up to 8 Q8_0 matrices that read the same input. T <= 8 tokens. Where the rows of a group belong is picked with plain values: indexing an array put it in private memory.
struct Mvs { const uint8_t* w[8] = {}; float* y[8] = {}; int N[8] = {}, first[9] = {}, parts = 0, K = 0; void add(const uint8_t* a, int n, int k, float* to) { if (parts == 8 || (parts && k != K) || n % 16) throw std::logic_error("Mvs: bad part"); w[parts] = a; y[parts] = to; N[parts] = n; K = k; first[parts + 1] = first[parts] + n / 16; parts++; } };
template <int T> void many_mv(sycl::queue& q, Mvs m, ActM x) {
    constexpr MFmt F = MFmt::Q8_0; constexpr int SLM = 32 * 64 * T; static_assert(m_table<F>() == 0 && T <= 8 && SLM <= kMaxSlm); for (int i = m.parts + 1; i < 8; i++) m.first[i] = 1 << 30; const int K = m.K, R = m.first[m.parts], Q = mixed_split(K, R * 16), C = K / 256 / Q;
    q.parallel_for(sycl::nd_range<1>(size_t(R) * Q, Q), [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { es::slm_init<SLM>(); const int me = int(it.get_local_linear_id()), g = int(it.get_group_linear_id()); const uint8_t* w = m.w[0]; float* y = m.y[0]; int N = m.N[0], row = g;
#pragma unroll
        for (int i = 1; i < 8; i++) if (g >= m.first[i]) { w = m.w[i]; y = m.y[i]; N = m.N[i]; row = g - m.first[i]; }
        es::simd<float, 16 * T> acc = 0.0f; m_product<F, T, 1>(nullptr, w + size_t(row) * (K / 256) * m_unit<F>(), x.q, x.d, x.s, size_t(K), me * C, (me + 1) * C, acc);
        if (Q > 1) { es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T); }
#pragma unroll
        for (int t = 0; t < T; t++) es::block_store<float, 16>(y + size_t(t) * N + row * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), es::properties{es::alignment<4>}); });
}
// What becomes of the first matrices' results, for n <= 8 tokens: the question's input normalized, the new row kept, and the rows of 4 or 128 tokens. ratio: 0, 4 or 128.
// The past is written while it is read: the rows written are at least 8 tokens away from those read.
struct Settle { int ratio = 0; const float *lq = nullptr, *qa_norm = nullptr, *kf = nullptr, *kv_norm = nullptr, *tab = nullptr; ActM la{}; Cache c{}; Squeeze a{}, x{}; float *past = nullptr, *xpast = nullptr; };
template <int BITS = 8> void settle(sycl::queue& q, int n, Settle s, const Win* win) {
    constexpr int WG = 512; if (n > 8) throw std::logic_error("settle: too many tokens"); const int WA = s.ratio == 4 ? 2 * HD : HD, G1 = n, G2 = G1 + 1, G3 = G2 + (s.ratio ? n : 0), G4 = G3 + (s.ratio == 4 ? n : 0), G5 = G4 + (s.ratio ? n * WA / WG : 0), G6 = G5 + (s.ratio == 4 ? (n * 2 * ID + WG - 1) / WG : 0);
    q.submit([&](sycl::handler& hd) { sycl::local_accessor<float, 1> slm(BITS < 8 ? HD : 1, hd); hd.parallel_for(sycl::nd_range<1>(size_t(G6) * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int g = int(it.get_group_linear_id()), b = sg.get_group_linear_id(), ln = sg.get_local_linear_id();
        if (g < G1) { constexpr int P = QL / 256; float v[16], z = 0; const float* x = s.lq + size_t(g) * QL + b * 256; if (b < P) _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = blk1(sg, x + r * 16); z += v[r] * v[r]; } const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), z, sycl::plus<float>()) / QL + EPS); if (b >= P) return;
            _Pragma("unroll") for (int r = 0; r < 16; r++) v[r] *= f * blk1(sg, s.qa_norm + b * 256 + r * 16); _Pragma("unroll") for (int h = 0; h < 2; h++) m_quant<QL>(sg, ln, v + h * 8, size_t(g), b * 2 + h, s.la); return; }
        if (g < G2) { if (b < n) near_one<BITS>(sg, size_t(b), s.kf, s.kv_norm, s.tab, s.c, win); return; }
        if (g < G3) { if (s.ratio == 4) compress_one<4, HD, BITS>(it, g - G2, s.a, s.tab, win, &slm[0]); else compress_one<128, HD, BITS>(it, g - G2, s.a, s.tab, win, &slm[0]); return; }
        if (g < G4) { compress_one<4, ID, BITS>(it, g - G3, s.x, s.tab, win, &slm[0]); return; }
        const bool idx = g >= G5; const int W = idx ? 2 * ID : WA, i = (g - (idx ? G5 : G4)) * WG + b * 16, t = i / W, c = i % W, P = !idx && s.ratio == 128 ? past_rows<128>() : past_rows<4>(); if (t >= n) return; float* o = (idx ? s.xpast : s.past) + size_t((win->pos + t) & (P - 1)) * 2 * W + c; const Squeeze& z = idx ? s.x : s.a; put(sg, o, blk1(sg, z.kv + i)); put(sg, o + W, blk1(sg, z.gate + i)); }); });
}
// Both kinds of questions and the list of rows to look at. idx: the index is searched afterwards; if not, and with rows of 4, all of those are looked at.
struct Asked { const float *qf = nullptr, *iq = nullptr, *pw = nullptr, *tab = nullptr; int8_t *qi = nullptr, *xi = nullptr; float *qs = nullptr, *xs = nullptr; int* ids = nullptr; int N = 0, ratio = 0; bool idx = false; };
template <int BITS = 8> void ask_all(sycl::queue& q, int n, Asked s, const Win* win) {
    const int G1 = n * QH, G2 = G1 + (s.idx ? n * IH : 0), G3 = G2 + (n * s.N + 15) / 16; q.parallel_for(sycl::nd_range<1>(size_t(G3) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { auto sg = it.get_sub_group(); const int g = int(it.get_group_linear_id());
        if (g < G1) { ask_one<HD, QH, true, BITS>(sg, g, s.qf, nullptr, 0.044194173824159216f, s.tab, s.qi, s.qs, win, 0); return; }  // 1 / sqrt(512)
        if (g < G2) { ask_one<ID, IH, false, BITS>(sg, g - G1, s.iq, s.pw, 0.011048543456039806f, s.tab, s.xi, s.xs, win, 0); return; }  // 1 / sqrt(128) / sqrt(64)
        const int id = (g - G2) * 16 + int(sg.get_local_linear_id()), t = id / s.N, i = id % s.N, p = win->pos + t; if (t >= n) return; const int far_ = i - LATEST; s.ids[id] = i < LATEST ? (p >= i ? (p - i) & (RING - 1) : -1) : far_ < (p + 1) / (s.ratio == 4 ? 4 : 128) ? RING + far_ : -1; });
}
// Gate and up of every job of a run, both read the same input: expert_mat twice in one launch.
template <MFmt F, int N, int K, int T, int Q, int G> void expert_pair(sycl::queue& q, Run r, size_t off2, ActM x, bool shared, float* y1, float* y2, const void* tab) {
    static_assert(Q == 1 || G == 1); constexpr int R = N / 16 / G, U = K / 256, C = U / Q; static_assert(U % Q == 0 && N / 16 % G == 0); launch_esimd<Q, Q * 64 * T>(q, size_t(r.jobs) * 2 * R, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL { if constexpr (Q > 1) es::slm_init<Q * 64 * T>(); es::properties a4{es::alignment<4>};
        const int me = int(it.get_local_linear_id()), id = int(it.get_group_linear_id()), j = id / (2 * R), half_ = id % (2 * R), up = half_ / R, first = half_ % R * G; es::simd<int, 1> ex = es::block_load<int, 1>(r.expert + j, a4); const int e = ex[0]; if (e < 0) return; es::simd<uint64_t, 1> tp = es::block_load<uint64_t, 1>(reinterpret_cast<const uint64_t*>(r.table + e), es::properties{es::alignment<8>}); if (uint64_t(tp[0]) == 0) return;
        const uint8_t* w = reinterpret_cast<const uint8_t*>(uint64_t(tp[0])) + (up ? off2 : 0); float* y = up ? y2 : y1; const size_t in = shared ? 0 : j;
        for (int g = first; g < first + G; g++) { es::simd<float, 16 * T> acc = 0.0f; m_product<F, T, 1, false>(tab, w + size_t(g) * U * m_unit<F>(), x.q + in * K * 8, x.d + in * (K / 16), x.s + in * (K / 2), size_t(K), me * C, (me + 1) * C, acc);
            if constexpr (Q > 1) { es::slm_block_store<float, 16 * T>(me * 64 * T, acc); es::barrier(); if (me) return; for (int o = 1; o < Q; o++) acc += es::slm_block_load<float, 16 * T>(o * 64 * T); }
#pragma unroll
            for (int t = 0; t < T; t++) es::block_store<float, 16>(y + (size_t(j) * T + t) * N + g * 16, es::simd<float, 16>(acc.template select<16, 1>(t * 16)), a4); } });
}
} // namespace b4a::ds4
