// DFlash2 (z-lab): a small model that guesses a whole block of tokens at once, from the big model's inner states.
// It has a 5-layer transformer with a window of 2048 tokens. For each place in the block it names 16 candidates, and a small pair table
// picks the chain. It keeps its own cache, filled from the states the big model has at five of its layers.
// Reference: llama.cpp src/models/dflash.cpp, dflash2.cpp and common/speculative.cpp (MIT).
// Its matrices are converted to int8 when loading, so that one XMX instruction multiplies 8 rows by the block's 8 tokens.
#pragma once
#include "kernels_ternary.hpp"
#include "loader.hpp"

namespace b4a {
namespace flash {
constexpr int E = 5120, FF = 17408, H = 32, KVH = 8, D = 128, KV = KVH * D, AD = H * D, LAYERS = 5, TAPS = 5, BLOCK = 8, GRP = E / 16, DYN = 4 * GRP, TOP = 16, RANK = 256, RING = 4096, SWA = 2048, SLICE = 512, PIECE = 256;
struct Rot { float c[D / 2], s[D / 2]; int pos, pad[15]; };
using Sg = sycl::sub_group;

// x += y (may be null), then RMS norm. The result goes to nf as floats and to o as int8 (either may be null).
inline void norm(sycl::queue& q, int n, float* x, const float* y, const float* w, float eps, ActB o, float* nf) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * 320, 320), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), t = it.get_group_linear_id(); float v[16], s = 0; float* xp = x + size_t(t) * E + g * 256;
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = xp[r * 16 + ln]; if (y) { v[r] += y[size_t(t) * E + g * 256 + r * 16 + ln]; xp[r * 16 + ln] = v[r]; } s += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / E + eps);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= f * w[g * 256 + r * 16 + ln]; if (nf) nf[size_t(t) * E + g * 256 + r * 16 + ln] = v[r]; }
        if (o.q) _Pragma("unroll") for (int m = 0; m < 8; m++) store_block<E>(sg, ln, g * 8 + m, v[2 * m], v[2 * m + 1], o.at(t, E));
    });
}
// int8 for n tokens of KI values, at(i) being value i of all of them. They become part `part` of KO-wide inputs, from token t0 on.
template <int KI, int KO, class At> void to_int8(sycl::queue& q, int n, ActB o, At at, int part = 0, int t0 = 0) {
    constexpr int S = KI / 32; q.parallel_for(sycl::nd_range<1>(size_t(n) * S * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t g = it.get_group_linear_id(); store_block<KO>(sg, ln, int(g % S) + part * S, at(g * 32 + ln), at(g * 32 + 16 + ln), o.at(t0 + int(g / S), KO)); });
}
// Each value becomes a mix of itself and the same value of the token before, in proportions the block itself decides for 16 values at a time.
inline void mix(sycl::queue& q, const float* h, const float* dyn, const float* base, int side, ActB o, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * (E / 32) * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / (E / 32), sb = g % (E / 32); const float *d = dyn + t * DYN + side * 2 * GRP, *b = base + side * 2 * E; float v[2];
        _Pragma("unroll") for (int k = 0; k < 2; k++) { const int c = sb * 32 + k * 16 + ln, u = sb * 2 + k; v[k] = (d[u] + b[c]) * h[t * E + c]; if (t) v[k] += (d[GRP + u] + b[E + c]) * h[(t - 1) * E + c]; }
        if (out) { out[g * 32 + ln] = v[0]; out[g * 32 + 16 + ln] = v[1]; } else store_block<E>(sg, ln, sb, v[0], v[1], o.at(t, E));
    });
}
inline void turn(const Sg& sg, int ln, float* v, const float* w, const Rot& r, float eps) {  // norm of one head, then its rotary position
    float s = 0; _Pragma("unroll") for (int j = 0; j < 8; j++) s += v[j] * v[j]; const float f = sycl::rsqrt(sum_sg(sg, s) / D + eps); _Pragma("unroll") for (int j = 0; j < 8; j++) v[j] *= f * w[j * 16 + ln];
    _Pragma("unroll") for (int j = 0; j < 4; j++) { const float c = r.c[j * 16 + ln], z = r.s[j * 16 + ln], a = v[j], b = v[j + 4]; v[j] = a * c - b * z; v[j + 4] = a * z + b * c; }
}
// Keys and values of n tokens, into the cache: RING rows, used in turn.
inline void store_kv(sycl::queue& q, int n, const float* k, const float* v, const float* kn, const Rot* rot, float eps, half* kr, half* vr) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / KVH; float x[8]; _Pragma("unroll") for (int j = 0; j < 8; j++) x[j] = k[size_t(g) * D + j * 16 + ln];
        turn(sg, ln, x, kn, rot[t], eps); const size_t to = size_t(rot[t].pos & (RING - 1)) * KV + g % KVH * D + ln; _Pragma("unroll") for (int j = 0; j < 8; j++) { kr[to + j * 16] = half(x[j]); vr[to + j * 16] = half(v[size_t(g) * D + j * 16 + ln]); }
    });
}
// The block's 8 tokens see the window before them and each other, later ones too. Cache rows before `lo` hold nothing useful.
inline void attend(sycl::queue& q, const float* qp, const float* qn, const Rot* rot, float eps, const half* kr, const half* vr, int lo, float* out) {
    q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * H * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), part = sg.get_group_linear_id(), g = it.get_group_linear_id(), t = g / H, h = g % H, kh = h / (H / KVH), end = rot[0].pos + BLOCK, first = sycl::max(lo, rot[t].pos - SWA + 1), per = (end - first + 15) / 16;
        auto& m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16 * D]>(it.get_group());
        float x[8], a[8], M = -std::numeric_limits<float>::infinity(), S = 0; _Pragma("unroll") for (int j = 0; j < 8; j++) { x[j] = qp[g * D + j * 16 + ln]; a[j] = 0; } turn(sg, ln, x, qn, rot[t], eps);
        for (int p = first + part * per; p < sycl::min(end, first + (part + 1) * per); p++) { const size_t at = size_t(p & (RING - 1)) * KV + kh * D; const auto k = blk<half, 8>(sg, kr + at); float s = 0; _Pragma("unroll") for (int j = 0; j < 8; j++) s += x[j] * float(k[j]);
            s = sum_sg(sg, s) * 0.08838834764831845f; float w = 1; if (s > M) { const float f = sycl::exp(M - s); M = s; S *= f; _Pragma("unroll") for (int j = 0; j < 8; j++) a[j] *= f; } else w = sycl::exp(s - M);
            S += w; const auto v = blk<half, 8>(sg, vr + at); _Pragma("unroll") for (int j = 0; j < 8; j++) a[j] += w * float(v[j]); }
        const float all = sycl::reduce_over_group(it.get_group(), M, sycl::maximum<float>()), f = sycl::exp(M - all), sum = sycl::reduce_over_group(it.get_group(), ln == 0 ? S * f : 0.0f, sycl::plus<float>());
        _Pragma("unroll") for (int j = 0; j < 8; j++) m[part * D + j * 16 + ln] = a[j] * f; sycl::group_barrier(it.get_group());
        if (part < 8) { float z = 0; for (int p = 0; p < 16; p++) z += m[p * D + part * 16 + ln]; out[g * D + part * 16 + ln] = z / sum; }
    });
}
// The 16 best of every PIECE entries, for each of the block's tokens: value(t, i) and id(t, i) for i < n.
template <class V, class I> void best(sycl::queue& q, int n, V value, I id, float* ov, int* oi) {
    const int P = (n + PIECE - 1) / PIECE; q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * P * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / P, b = g % P * PIECE; constexpr int J = PIECE / 16; const float none = -std::numeric_limits<float>::infinity(); float v[J];
        _Pragma("unroll") for (int j = 0; j < J; j++) { const int i = b + j * 16 + ln; v[j] = i < n ? value(t, i) : none; }
        for (int u = 0; u < TOP; u++) { float x = none; int at = 0; _Pragma("unroll") for (int j = 0; j < J; j++) if (v[j] > x) { x = v[j]; at = j; }
            const float top = sycl::reduce_over_group(sg, x, sycl::maximum<float>()); const int who = sycl::reduce_over_group(sg, x == top ? ln : 15, sycl::minimum<int>());
            if (ln == who) { const int i = b + at * 16 + ln; ov[size_t(g) * TOP + u] = top; oi[size_t(g) * TOP + u] = i < n ? id(t, i) : 0; _Pragma("unroll") for (int j = 0; j < J; j++) if (j == at) v[j] = none; } }
    });
}

// int8 matrices, kept the way the XMX instruction reads them: for 8 rows, each block of 32 values as 8 x 32 bytes, in the order of ActB;
// then fp16 scales, 8 for each block. S threads share 8 rows; each multiplies M groups of 8 tokens, so that the weights are read once for all.
constexpr size_t mat8_bytes(int K, int N) { return size_t(N) * K + size_t(N) * (K / 32) * 2; }
template <int K, int S, int M> void mat8(sycl::queue& q, const uint8_t* w, int N, ActB x, int n, float* y) {
    constexpr int P = K / 32, C = P / S, WG = 16; static_assert(P % S == 0 && C % 2 == 0 && WG % S == 0); const int rows = N / 8, B = n / (8 * M); const size_t jobs = size_t(rows) * S;
    launch_esimd<WG, WG * 256 * M>(q, (jobs + WG - 1) / WG * B, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
        es::slm_init<WG * 256 * M>(); const int g = int(it.get_group_linear_id()), me = int(it.get_local_linear_id()), j = g / B * WG + me, r = j / S, s = j % S, t0 = g % B * M; es::simd<float, 64 * M> acc = 0.0f; es::properties al{es::alignment<16>};
        if (r < rows) { const uint8_t* wr = w + size_t(r) * K * 8; const half* sc = reinterpret_cast<const half*>(w + size_t(N) * K) + size_t(r) * P * 8;
            for (int p = s * C; p < (s + 1) * C; p += 2) { es::simd<int8_t, 512> a = es::block_load<int8_t, 512>(reinterpret_cast<const int8_t*>(wr + p * 256), es::properties{es::alignment<64>}); es::simd<half, 16> sh = es::block_load<half, 16>(sc + p * 8, al); es::simd<float, 16> sw = es::convert<float>(sh);
#pragma unroll
                for (int k = 0; k < 2; k++) { es::simd<int8_t, 256> A = a.template select<256, 1>(k * 256);
#pragma unroll
                    for (int m = 0; m < M; m++) { es::simd<int8_t, 256> X = es::block_load<int8_t, 256>(reinterpret_cast<const int8_t*>(x.q + size_t(t0 + m) * K * 8 + (p + k) * 256), es::properties{es::alignment<64>}); F8 d = es::block_load<float, 8>(x.s + size_t(t0 + m) * (K / 2) + (p + k) * 16, es::properties{es::alignment<64>});
                        es::simd<float, 64> f = es::convert<float>(es::simd<int32_t, 64>(es::xmx::dpas<8, 8, int32_t>(X, A)));
#pragma unroll
                        for (int i = 0; i < 8; i++) { F8 e = d * sw.template replicate_w<8, 1>(k * 8 + i); acc.template select<8, 1>(m * 64 + i * 8) += f.template select<8, 1>(i * 8) * e; } } } } }
        if constexpr (S > 1) { es::slm_block_store<float, 64 * M>(me * 256 * M, acc); es::barrier(); if (s) return;
            for (int o = 1; o < S; o++) acc += es::slm_block_load<float, 64 * M>((me + o) * 256 * M); }
        if (r < rows) for (int m = 0; m < M; m++) for (int t = 0; t < 8; t++) { F8 v = acc.template select<8, 8>(m * 64 + t); es::block_store<float, 8>(y + size_t((t0 + m) * 8 + t) * N + r * 8, v, es::properties{es::alignment<4>}); }
    });
}
inline void pack8(const float* v, int K, int row, uint8_t* w, half* sc) {  // one row into its place among 8
    const int I = sub_per_lane(K); for (int sb = 0; sb < K / 32; sb++) { const int p = sb % I * 16 + sb / I; const float* x = v + sb * 32; float mx = 0; for (int i = 0; i < 32; i++) mx = std::max(mx, std::fabs(x[i])); const half d = half(mx / 127.0f); const float f = float(d); sc[p * 8 + row] = d;
        for (int i = 0; i < 32; i++) w[p * 256 + row * 32 + i] = uint8_t(int8_t(f > 0 ? std::clamp(int(std::lrint(x[i] / f)), -127, 127) : 0)); }
}

// One row of any matrix in the file, as floats.
inline void row(uint32_t type, const uint8_t* p, int K, float* out) {
    if (with_fmt(type, [&]<Fmt F> { int8_t w[256]; float s[16]; for (int b = 0; b < K / 256; b++) { decode_block<F>(p + size_t(b) * Tr<F>::block, w, s); for (int i = 0; i < 256; i++) out[b * 256 + i] = s[i / 16] * float(w[i]); } })) return;
    thread_local std::vector<int> w; thread_local std::vector<double> s, m; w.resize(K); s.resize(K / 16); m.resize(K / 16);
    if (!with_dfmt(type, [&]<DFmt F> { decode_row<F>(p, K, w.data(), s.data(), m.data()); })) throw std::runtime_error("the drafter has a matrix in a format without a decoder"); for (int i = 0; i < K; i++) out[i] = float(s[i / 16] * w[i] - m[i / 16]);
}

class Flash {
    struct Mat { const char* name; int K, N; };
    static constexpr Mat kFc{"fc.weight", TAPS * E, E}, kSel{"selector_hidden.weight", E, RANK};
    static constexpr Mat kLayer[] = {{"attn_conv_proj.weight", E, DYN}, {"attn_q.weight", E, AD}, {"attn_k.weight", E, KV}, {"attn_v.weight", E, KV}, {"attn_output.weight", AD, E}, {"ffn_conv_proj.weight", E, DYN}, {"ffn_gate.weight", E, FF}, {"ffn_up.weight", E, FF}, {"ffn_down.weight", FF, E}};
    enum { AConv, Q, K, V, Out, FConv, Gate, Up, Down, MATS };
    static constexpr const char* kVec[] = {"attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_conv_base", "ffn_conv_base"}; static constexpr int kVecN[] = {E, E, D, D, 4 * E, 4 * E};
    enum { NAttn, NFfn, NQ, NK, BAttn, BFfn, VECS };
    struct Layer { const uint8_t* w[MATS]; const float* f[VECS]; half *kr, *vr; };
    static size_t mat_bytes(const Mat& m) { return mat8_bytes(m.K, m.N); }
    static std::string in(int l, const char* n) { return "blk." + std::to_string(l) + "." + n; }

    sycl::queue q; Gguf f; float eps = 1e-6f; double base = 1e7; Layer L[LAYERS]; const uint8_t *fc, *sel; const float *enc, *fin; int* map; std::vector<int> to_target; std::unordered_map<int, int> from_target; std::vector<uint8_t> tab[2]; uint32_t tab_type[2]; size_t tab_row[2];
    ActB T, FA, A, AO, AF; float *FO, *KO, *VO, *X, *Y, *HN, *DY, *QO, *AV, *G, *U, *SEL, *V1, *V2; int *I1, *I2; Rot *R, *host_r; float *host_x, *host_sel, *host_v; int* host_i; int cap, slot = 0, lo = 0, hi = 0, mask = 0; std::vector<float> mask_row;

    // Places everything in PARTS blocks of memory, one for each layer and one for the rest, and returns their sizes. With at = null it only counts.
    std::vector<uint64_t> layout(uint8_t* const* at, int batch) {
        std::vector<uint64_t> sizes(PARTS); int part = LAYERS; auto take = [&]<class X>(X*& p, size_t n) { uint64_t& used = sizes[part]; p = at ? reinterpret_cast<std::remove_const_t<X>*>(at[part] + used) : nullptr; used = (used + n * sizeof(X) + 63) & ~uint64_t(63); }; auto act = [&](ActB& a, size_t n, int k) { take(a.q, n * k); take(a.s, n * (k / 16)); };
        take(fc, mat_bytes(kFc)); take(sel, mat_bytes(kSel)); take(enc, E); take(fin, E); take(map, f.tensors.at("selector_successor.weight").dims[1]);
        for (auto& l : L) { part = int(&l - L); for (int i = 0; i < MATS; i++) take(l.w[i], mat_bytes(kLayer[i])); for (int i = 0; i < VECS; i++) take(l.f[i], kVecN[i]); take(l.kr, size_t(RING) * KV); take(l.vr, size_t(RING) * KV); } part = LAYERS;
        cap = std::max(batch, 32); const size_t s = std::min(cap, SLICE), n1 = size_t(BLOCK) * ((f.tensors.at("selector_successor.weight").dims[1] + PIECE - 1) / PIECE) * TOP; act(T, cap, TAPS * E); act(FA, s, E); take(FO, s * E); take(KO, s * KV); take(VO, s * KV); take(R, std::max<size_t>(cap, 64 * BLOCK));
        take(X, BLOCK * E); take(Y, BLOCK * E); take(HN, BLOCK * E); take(DY, BLOCK * DYN); take(QO, BLOCK * AD); take(AV, BLOCK * AD); take(G, BLOCK * FF); take(U, BLOCK * FF); take(SEL, BLOCK * RANK); act(A, BLOCK, E); act(AO, BLOCK, AD); act(AF, BLOCK, FF);
        take(V1, n1); take(I1, n1); take(V2, n1 / PIECE * TOP + BLOCK * TOP); take(I2, n1 / PIECE * TOP + BLOCK * TOP); return sizes;
    }
    std::vector<uint8_t> read(const Tensor& t) { std::vector<uint8_t> b(t.bytes); f.read(t.offset, b.data(), t.bytes); return b; }
    void put(const Mat& m, const std::string& n, const uint8_t* to) {
        const Tensor& t = f.at(n); if (t.dims.size() != 2 || t.dims[0] != uint64_t(m.K) || t.dims[1] != uint64_t(m.N)) throw std::runtime_error(f.path + ": " + n + " has another shape than DFlash2 for this model"); const auto src = read(t); const size_t rb = t.bytes / m.N;
        std::unique_ptr<uint8_t, std::function<void(uint8_t*)>> host(sycl::malloc_host<uint8_t>(mat_bytes(m), q), [&](uint8_t* p) { sycl::free(p, q); }); if (!host) throw std::runtime_error("no memory to load the drafter");
        half* sc = reinterpret_cast<half*>(host.get() + size_t(m.N) * m.K); parallel_for(m.N / 8, [&](int g) { std::vector<float> v(m.K); for (int r = 0; r < 8; r++) { row(t.type, src.data() + (g * 8 + r) * rb, m.K, v.data()); pack8(v.data(), m.K, r, host.get() + size_t(g) * m.K * 8, sc + size_t(g) * (m.K / 32) * 8); } }, 12);
        q.memcpy(const_cast<uint8_t*>(to), host.get(), mat_bytes(m)).wait_and_throw();
    }
    void put_f(const std::string& n, int N, const float* to) { const Tensor& t = f.at(n); if (t.type != 0 || t.bytes != uint64_t(N) * 4) throw std::runtime_error(f.path + ": " + n + " should be " + std::to_string(N) + " floats"); const auto b = read(t); q.memcpy(const_cast<float*>(to), b.data(), b.size()).wait_and_throw(); }
    template <int K_> void mul(const uint8_t* w, int N, ActB x, int n, float* y) { constexpr int few = K_ == FF ? 8 : 4; if (n % 32 == 0) mat8<K_, few, 4>(q, w, N, x, n, y); else if (N > 8192) mat8<K_, 2, 1>(q, w, N, x, n, y); else if (N > 2048) mat8<K_, 8, 1>(q, w, N, x, n, y); else mat8<K_, 16, 1>(q, w, N, x, n, y); }
    void turns(Rot* r, int pos, int rope, int n) { for (int i = 0; i < n; i++) { r[i].pos = pos + i; for (int j = 0; j < D / 2; j++) { const double a = double(rope + i) * std::pow(base, -double(j) / (D / 2)); r[i].c[j] = float(std::cos(a)); r[i].s[j] = float(std::sin(a)); } } }
    void table_row(int which, int id, float* out) const { row(tab_type[which], tab[which].data() + size_t(id) * tab_row[which], RANK, out); }

public:
    static constexpr int PARTS = LAYERS + 1;
    Flash(sycl::queue qq, const std::string& path) : q(qq), f(path) {
        auto want = [&](const char* k, int v) { if (f.arch_int(k, -1) != v) throw std::runtime_error(path + ": " + k + " is not " + std::to_string(v) + ", this drafter is not supported"); };
        want("block_count", LAYERS); want("embedding_length", E); want("feed_forward_length", FF); want("attention.head_count", H); want("attention.head_count_kv", KVH); want("block_size", BLOCK); want("conv_kernel_size", 2); want("conv_group_size", 16); want("selector_rank", RANK); want("selector_top_k", TOP); want("attention.sliding_window", SWA);
    }
    std::vector<uint64_t> parts(int batch) { return layout(nullptr, batch); }
    // embed(id, out) gives the big model's embedding. tokens: its vocabulary.
    template <class Embed> void load(uint8_t* const* at, int batch, const std::vector<std::string>& tokens, Embed embed) {
        layout(at, batch); put(kFc, kFc.name, fc); put(kSel, kSel.name, sel); put_f("enc.output_norm.weight", E, enc); put_f("output_norm.weight", E, fin);
        for (int l = 0; l < LAYERS; l++) { for (int i = 0; i < MATS; i++) put(kLayer[i], in(l, kLayer[i].name), L[l].w[i]); for (int i = 0; i < VECS; i++) put_f(in(l, kVec[i]), kVecN[i], L[l].f[i]); }
        for (int i = 0; i < 2; i++) { const Tensor& t = f.at(i ? "selector_successor.weight" : "selector_predecessor.weight"); if (t.dims[0] != RANK) throw std::runtime_error(path() + ": bad pair table"); tab[i] = read(t); tab_type[i] = t.type; tab_row[i] = t.bytes / t.dims[1]; }
        const auto& mine = f.str_arrays.at("tokenizer.ggml.tokens"); if (mine.size() != f.at("selector_successor.weight").dims[1]) throw std::runtime_error(path() + ": vocabulary and pair table differ"); std::unordered_map<std::string, int> ids; for (size_t i = 0; i < tokens.size(); i++) ids.emplace(tokens[i], int(i));
        for (size_t i = 0; i < mine.size(); i++) { auto it = ids.find(mine[i]); if (it == ids.end()) throw std::runtime_error(path() + ": its token '" + mine[i] + "' is not in this model"); to_target.push_back(it->second); from_target.emplace(it->second, int(i)); }
        q.memcpy(map, to_target.data(), to_target.size() * 4).wait_and_throw(); const int64_t mk = f.arch_int("mask_token_id", -1); if (mk < 0 || size_t(mk) >= mine.size()) throw std::runtime_error(path() + ": no mask token"); mask_row.resize(E); embed(to_target[size_t(mk)], mask_row.data());
        auto pin = [&]<class X>(X*& p, size_t n) { p = sycl::malloc_host<X>(n, q); if (!p) throw std::runtime_error("no memory for the drafter"); }; pin(host_r, std::max<size_t>(cap, 64 * BLOCK)); pin(host_x, BLOCK * E); pin(host_sel, BLOCK * RANK); pin(host_v, size_t(BLOCK) * 4096); pin(host_i, size_t(BLOCK) * 4096);
        for (auto& l : L) { q.memset(l.kr, 0, size_t(RING) * KV * 2); q.memset(l.vr, 0, size_t(RING) * KV * 2); } q.wait_and_throw();
    }
    const std::string& path() const { return f.path; }
    std::vector<int> layers() const { std::vector<int> v; for (int64_t x : f.int_arrays.at("dflash.target_layers")) v.push_back(int(x)); if (v.size() != TAPS) throw std::runtime_error(f.path + ": wrong number of target layers"); return v; }

    void clear(int at = 0) { lo = hi = at; }
    void back(int at) { if (at > hi) clear(at); hi = at; lo = std::min(lo, at); }  // rows up to `at` are still there, unless the ring has come round
    // Notes the big model's state before one of its layers, for n tokens from token t0 of this pass on.
    void tap(int k, const float* x, int n, int t0) { to_int8<E, TAPS * E>(q, n, T, [=](size_t i) { return x[i]; }, k, t0); }
    // Adds the n tokens just noted to the cache.
    void inject(int n, int pos, int rope) {
        Rot *h = host_r, *d = R; if (n <= BLOCK) { slot = (slot + 1) % 64; h += slot * BLOCK; d += slot * BLOCK; } turns(h, pos, rope, n); q.memcpy(d, h, size_t(n) * sizeof(Rot));
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s), k8 = (k + 7) / 8 * 8; mul<TAPS * E>(fc, E, T.at(s, TAPS * E), k8, FO); norm(q, k8, FO, nullptr, enc, eps, FA, nullptr);
            for (auto& l : L) { mul<E>(l.w[K], KV, FA, k8, KO); mul<E>(l.w[V], KV, FA, k8, VO); store_kv(q, k, KO, VO, l.f[NK], d + s, eps, l.kr, l.vr); } }
        if (pos != hi) lo = pos; hi = pos + n; lo = std::max(lo, hi + BLOCK - RING);
    }
    // Guesses 7 tokens to follow `token`, which stands at pos. head(x): the big model's output matrix, from the last hidden states to floats [8][vocab].
    template <class Embed, class Head> void guess(int token, int pos, int rope, int vocab, Embed embed, Head head, int* out) {
        embed(token, host_x); for (int i = 1; i < BLOCK; i++) std::copy(mask_row.begin(), mask_row.end(), host_x + i * E); q.memcpy(X, host_x, size_t(BLOCK) * E * 4);
        slot = (slot + 1) % 64; Rot *h = host_r + slot * BLOCK, *d = R + slot * BLOCK; turns(h, pos, rope, BLOCK); q.memcpy(d, h, BLOCK * sizeof(Rot)); const ActB none{nullptr, nullptr};
        for (int i = 0; i < LAYERS; i++) { auto& l = L[i];
            norm(q, BLOCK, X, i ? Y : nullptr, l.f[NAttn], eps, A, HN); mul<E>(l.w[AConv], DYN, A, BLOCK, DY); mix(q, HN, DY, l.f[BAttn], 0, A, nullptr); mul<E>(l.w[Q], AD, A, BLOCK, QO); mul<E>(l.w[K], KV, A, BLOCK, KO); mul<E>(l.w[V], KV, A, BLOCK, VO);
            store_kv(q, BLOCK, KO, VO, l.f[NK], d, eps, l.kr, l.vr); attend(q, QO, l.f[NQ], d, eps, l.kr, l.vr, lo, AV); { const float* a = AV; to_int8<AD, AD>(q, BLOCK, AO, [=](size_t j) { return a[j]; }); } mul<AD>(l.w[Out], E, AO, BLOCK, HN); mix(q, HN, DY, l.f[BAttn], 1, none, Y);
            norm(q, BLOCK, X, Y, l.f[NFfn], eps, A, HN); mul<E>(l.w[FConv], DYN, A, BLOCK, DY); mix(q, HN, DY, l.f[BFfn], 0, A, nullptr); mul<E>(l.w[Gate], FF, A, BLOCK, G); mul<E>(l.w[Up], FF, A, BLOCK, U); { const float *g = G, *u = U; to_int8<FF, FF>(q, BLOCK, AF, [=](size_t j) { return silu(g[j]) * u[j]; }); }
            mul<FF>(l.w[Down], E, AF, BLOCK, HN); mix(q, HN, DY, l.f[BFfn], 1, none, Y); }
        norm(q, BLOCK, X, Y, fin, eps, A, HN); mul<E>(sel, RANK, A, BLOCK, SEL); const float* lg = head(HN); const int n0 = int(to_target.size()), n1 = (n0 + PIECE - 1) / PIECE * TOP, n2 = (n1 + PIECE - 1) / PIECE * TOP; { const int* m = map; best(q, n0, [=](int t, int i) { return lg[size_t(t) * vocab + m[i]]; }, [](int, int i) { return i; }, V1, I1); }
        { const float* v = V1; const int* w = I1; best(q, n1, [=](int t, int i) { return v[t * n1 + i]; }, [=](int t, int i) { return w[t * n1 + i]; }, V2, I2); } q.memcpy(host_v, V2, size_t(BLOCK) * n2 * 4); q.memcpy(host_i, I2, size_t(BLOCK) * n2 * 4); q.memcpy(host_sel, SEL, BLOCK * RANK * 4).wait_and_throw();
        auto it = from_target.find(token); int before = it == from_target.end() ? -1 : it->second; float a[RANK], b[RANK]; std::vector<int> ord(n2);
        for (int t = 1; t < BLOCK; t++) { const float* v = host_v + t * n2; const int* id = host_i + t * n2; for (int i = 0; i < n2; i++) ord[i] = i; std::partial_sort(ord.begin(), ord.begin() + TOP, ord.end(), [&](int x, int y) { return v[x] > v[y]; });
            if (before >= 0) { table_row(0, before, a); for (int r = 0; r < RANK; r++) a[r] *= host_sel[t * RANK + r]; } float top = -INFINITY; int pick = id[ord[0]];  // a token the drafter does not know has no pair scores
            for (int c = 0; c < TOP; c++) { const int j = ord[c]; float s = v[j]; if (before >= 0) { table_row(1, id[j], b); for (int r = 0; r < RANK; r++) s += a[r] * b[r]; } if (s > top) { top = s; pick = id[j]; } } before = pick; out[t - 1] = to_target[size_t(pick)]; }
    }
};
} // namespace flash
} // namespace b4a
