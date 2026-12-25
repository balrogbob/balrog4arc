// DFlash2 (z-lab): a small model that guesses a whole block of tokens at once, from the big model's inner states.
// It has a 5-layer transformer with a window of 2048 tokens. For each place in the block it names 16 candidates, and a small pair table
// picks the chain. It keeps its own cache, filled from the states the big model has at five of its layers.
// It comes in a GGUF with its own vocabulary, or in the pack format of the Strata engine, which shares the big model's.
// Reference: llama.cpp src/models/dflash.cpp, dflash2.cpp and common/speculative.cpp (MIT).
// The first DFlash works too (PLAIN): no pair table and no convolutions, but an output matrix of its own over the tokens worth guessing.
// Its matrices stay in their own formats (kernels_mixed.hpp). Formats without a kernel here become Q8_0.
#pragma once
#include "kernels_ternary.hpp"
#include "kernels_mixed.hpp"
#include "loader.hpp"
#include <filesystem>
#include <fstream>
#include <sstream>

namespace b4a {
namespace flash {
template <MFmt... F> struct Formats {};
constexpr int BLOCK = 8;  // tokens in a block, if the model does not say otherwise
using Sg = sycl::sub_group;
// Reads a pack's header into the names and keys of the GGUF form. Layout: "DF2P", a version, the length of the text, then lines of
// "cfg key value" and "t name format rows columns offset bytes"; the data follows the text.
inline void read_pack(Gguf& f) {
    uint32_t top[3]; f.read(0, top, 12); if (top[1] != 1 || top[2] > 1u << 20) throw std::runtime_error(f.path + ": unknown drafter pack"); std::string text(top[2], 0); f.read(12, text.data(), text.size()); std::istringstream in(text.substr(0, text.find('\0'))); std::string line; f.strs["general.architecture"] = "dflash";
    static const std::pair<const char*, const char*> kCfg[] = {{"hidden", "embedding_length"}, {"layers", "block_count"}, {"heads", "attention.head_count"}, {"kv_heads", "attention.head_count_kv"}, {"inter", "feed_forward_length"}, {"block", "block_size"}, {"conv_kernel", "conv_kernel_size"}, {"conv_group", "conv_group_size"}, {"rank", "selector_rank"}, {"top_k", "selector_top_k"}, {"window", "attention.sliding_window"}, {"mask_token", "mask_token_id"}};
    static const std::pair<const char*, const char*> kName[] = {{"hidden_norm.weight", "enc.output_norm.weight"}, {"norm.weight", "output_norm.weight"}, {"candidate_selector.hidden_projection.weight", "selector_hidden.weight"}, {"candidate_selector.predecessor_codebook", "selector_predecessor.weight"}, {"candidate_selector.successor_codebook", "selector_successor.weight"}},
        kPart[] = {{"self_attn.q_proj.weight", "attn_q.weight"}, {"self_attn.k_proj.weight", "attn_k.weight"}, {"self_attn.v_proj.weight", "attn_v.weight"}, {"self_attn.o_proj.weight", "attn_output.weight"}, {"mlp.gate_proj.weight", "ffn_gate.weight"}, {"mlp.up_proj.weight", "ffn_up.weight"}, {"mlp.down_proj.weight", "ffn_down.weight"}, {"attention_conv.kernel_projection.weight", "attn_conv_proj.weight"}, {"mlp_conv.kernel_projection.weight", "ffn_conv_proj.weight"},
            {"input_layernorm.weight", "attn_norm.weight"}, {"post_attention_layernorm.weight", "ffn_norm.weight"}, {"self_attn.q_norm.weight", "attn_q_norm.weight"}, {"self_attn.k_norm.weight", "attn_k_norm.weight"}, {"attention_conv.base_kernel", "attn_conv_base"}, {"mlp_conv.base_kernel", "ffn_conv_base"}};
    while (std::getline(in, line) && line != "end") { std::istringstream w(line); std::string kind, name; w >> kind >> name;
        if (kind == "cfg") { std::string v; w >> v; for (auto& [a, b] : kCfg) if (name == a) f.ints[std::string("dflash.") + b] = std::stoll(v); if (name == "taps") { std::replace(v.begin(), v.end(), ',', ' '); std::istringstream t(v); for (int x; t >> x;) f.int_arrays["dflash.target_layers"].push_back(x); } }
        else if (kind == "t") { std::string type; uint64_t rows = 0, cols = 0, at = 0, bytes = 0; w >> type >> rows >> cols >> at >> bytes; if (!w) throw std::runtime_error(f.path + ": bad line in the header: " + line);
            if (name.rfind("layers.", 0) == 0) { const size_t d = name.find('.', 7); for (auto& [a, b] : kPart) if (name.substr(d + 1) == a) { name = "blk." + name.substr(7, d - 7) + "." + b; break; } } else for (auto& [a, b] : kName) if (name == a) { name = b; break; }
            Tensor t; t.type = type == "f32" ? 0 : type == "q4_0" ? 2 : type == "q8_0" ? 8 : 999; const auto info = block_info(t.type); if (!info.weights || rows * cols / info.weights * info.bytes != bytes || 12 + top[2] + at + bytes > f.file_size) throw std::runtime_error(f.path + ": bad tensor " + name);
            t.dims = cols == 1 ? std::vector<uint64_t>{rows} : std::vector<uint64_t>{cols, rows}; t.offset = 12 + top[2] + at; t.bytes = bytes; f.tensors[name] = t; } }
}
// E: width, FF: its inner width, H and KVH: heads of the queries and of the cache. Those of the model it drafts for are the same E.
// PLAIN: the last layer sees everything there is; here, what the cache holds.
template <int E, int FF, int H, int KVH, int LAYERS = 5, int TAPS = 5, int SWA = 2048, bool PLAIN = false, int PLACES = flash::BLOCK> struct Sized {
static constexpr int BLOCK = PLACES;
static constexpr int D = 128, KV = KVH * D, AD = H * D, GRP = E / 16, DYN = 4 * GRP, TOP = 16, RANK = 256, RING = PLAIN ? 8192 : 4096, SLICE = 512, PIECE = 256, OWN = 65536;
struct Rot { float c[D / 2], s[D / 2]; int pos, pad[15]; };

// x += y (may be null), then RMS norm. The result goes to nf as floats and to o as int8 (either may be null).
static void norm(sycl::queue& q, int n, float* x, const float* y, const float* w, float eps, ActM o, float* nf) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * E / 16, E / 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = sg.get_group_linear_id(), t = it.get_group_linear_id(); float v[16], s = 0; float* xp = x + size_t(t) * E + g * 256;
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] = xp[r * 16 + ln]; if (y) { v[r] += y[size_t(t) * E + g * 256 + r * 16 + ln]; xp[r * 16 + ln] = v[r]; } s += v[r] * v[r]; }
        const float f = sycl::rsqrt(sycl::reduce_over_group(it.get_group(), s, sycl::plus<float>()) / E + eps);
        _Pragma("unroll") for (int r = 0; r < 16; r++) { v[r] *= f * w[g * 256 + r * 16 + ln]; if (nf) nf[size_t(t) * E + g * 256 + r * 16 + ln] = v[r]; }
        if (o.q) _Pragma("unroll") for (int h = 0; h < 2; h++) m_quant<E>(sg, ln, v + h * 8, t, g * 2 + h, o);
    });
}
// int8 for n tokens of KI values, at(i) being value i of all of them. They become part `part` of KO-wide inputs, from token t0 on.
template <int KI, int KO, class At> static void to_int8(sycl::queue& q, int n, ActM o, At at, int part = 0, int t0 = 0) {
    constexpr int S = KI / 128; q.parallel_for(sycl::nd_range<1>(size_t(n) * S * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(); const size_t g = it.get_group_linear_id(); float v[8]; _Pragma("unroll") for (int r = 0; r < 8; r++) v[r] = at(g * 128 + r * 16 + ln); m_quant<KO>(sg, ln, v, size_t(t0) + g / S, int(g % S) + part * S, o); });
}
// Each value becomes a mix of itself and the same value of the token before, in proportions the block itself decides for 16 values at a time.
static void mix(sycl::queue& q, const float* h, const float* dyn, const float* base, int side, ActM o, float* out) {
    auto value = [=](int t, int c) { const float *d = dyn + t * DYN + side * 2 * GRP, *b = base + side * 2 * E; const int u = c / 16; float v = (d[u] + b[c]) * h[t * E + c]; if (t) v += (d[GRP + u] + b[E + c]) * h[(t - 1) * E + c]; return v; };
    if (out) q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * E, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] { const int i = int(it.get_global_linear_id()); out[i] = value(i / E, i % E); });
    else to_int8<E, E>(q, BLOCK, o, [=](size_t i) { return value(int(i / E), int(i % E)); });
}
static void turn(const Sg& sg, int ln, float* v, const float* w, const Rot& r, float eps) {  // norm of one head, then its rotary position
    float s = 0; _Pragma("unroll") for (int j = 0; j < 8; j++) s += v[j] * v[j]; const float f = sycl::rsqrt(sum_sg(sg, s) / D + eps); _Pragma("unroll") for (int j = 0; j < 8; j++) v[j] *= f * w[j * 16 + ln];
    _Pragma("unroll") for (int j = 0; j < 4; j++) { const float c = r.c[j * 16 + ln], z = r.s[j * 16 + ln], a = v[j], b = v[j + 4]; v[j] = a * c - b * z; v[j + 4] = a * z + b * c; }
}
// Keys and values of n tokens, into the cache: RING rows, used in turn.
static void store_kv(sycl::queue& q, int n, const float* k, const float* v, const float* kn, const Rot* rot, float eps, half* kr, half* vr) {
    q.parallel_for(sycl::nd_range<1>(size_t(n) * KVH * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / KVH; float x[8]; _Pragma("unroll") for (int j = 0; j < 8; j++) x[j] = k[size_t(g) * D + j * 16 + ln];
        turn(sg, ln, x, kn, rot[t], eps); const size_t to = size_t(rot[t].pos & (RING - 1)) * KV + g % KVH * D + ln; _Pragma("unroll") for (int j = 0; j < 8; j++) { kr[to + j * 16] = half(x[j]); vr[to + j * 16] = half(v[size_t(g) * D + j * 16 + ln]); }
    });
}
// The block's tokens see the window before them and each other, later ones too. Cache rows before `lo` hold nothing useful.
static void attend(sycl::queue& q, const float* qp, const float* qn, const Rot* rot, float eps, const half* kr, const half* vr, int lo, float* out, int seen = SWA) {
    q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * H * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), part = sg.get_group_linear_id(), g = it.get_group_linear_id(), t = g / H, h = g % H, kh = h / (H / KVH), end = rot[0].pos + BLOCK, first = sycl::max(lo, rot[t].pos - seen + 1), per = (end - first + 15) / 16;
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
template <class V, class I> static void best(sycl::queue& q, int n, V value, I id, float* ov, int* oi) {
    const int P = (n + PIECE - 1) / PIECE; q.parallel_for(sycl::nd_range<1>(size_t(BLOCK) * P * 16, 16), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        auto sg = it.get_sub_group(); const int ln = sg.get_local_linear_id(), g = it.get_group_linear_id(), t = g / P, b = g % P * PIECE; constexpr int J = PIECE / 16; const float none = -std::numeric_limits<float>::infinity(); float v[J];
        _Pragma("unroll") for (int j = 0; j < J; j++) { const int i = b + j * 16 + ln; v[j] = i < n ? value(t, i) : none; }
        for (int u = 0; u < TOP; u++) { float x = none; int at = 0; _Pragma("unroll") for (int j = 0; j < J; j++) if (v[j] > x) { x = v[j]; at = j; }
            const float top = sycl::reduce_over_group(sg, x, sycl::maximum<float>()); const int who = sycl::reduce_over_group(sg, x == top ? ln : 15, sycl::minimum<int>());
            if (ln == who) { const int i = b + at * 16 + ln; ov[size_t(g) * TOP + u] = top; oi[size_t(g) * TOP + u] = i < n ? id(t, i) : 0; _Pragma("unroll") for (int j = 0; j < J; j++) if (j == at) v[j] = none; } }
    });
}

class Flash {
    struct Mat { const char* name; int K, N; };
    static constexpr Mat kFc{"fc.weight", TAPS * E, E}, kSel{PLAIN ? "output.weight" : "selector_hidden.weight", E, PLAIN ? OWN : RANK};
    static constexpr Mat kLayer[] = {{"attn_conv_proj.weight", E, DYN}, {"attn_q.weight", E, AD}, {"attn_k.weight", E, KV}, {"attn_v.weight", E, KV}, {"attn_output.weight", AD, E}, {"ffn_conv_proj.weight", E, DYN}, {"ffn_gate.weight", E, FF}, {"ffn_up.weight", E, FF}, {"ffn_down.weight", FF, E}};
    enum { AConv, Q, K, V, Out, FConv, Gate, Up, Down, MATS };
    static constexpr const char* kVec[] = {"attn_norm.weight", "ffn_norm.weight", "attn_q_norm.weight", "attn_k_norm.weight", "attn_conv_base", "ffn_conv_base"}; static constexpr int kVecN[] = {E, E, D, D, 4 * E, 4 * E};
    enum { NAttn, NFfn, NQ, NK, BAttn, BFfn, VECS };
    static constexpr bool no_mat(int i) { return PLAIN && (i == AConv || i == FConv); } static constexpr bool no_vec(int i) { return PLAIN && (i == BAttn || i == BFfn); }
    size_t words() const { return PLAIN ? size_t(OWN) : size_t(f.tensors.at("selector_successor.weight").dims[1]); }  // how many tokens it can guess
    struct Matrix { const uint8_t* p; uint32_t type; int K, N; }; struct Layer { Matrix w[MATS]; const float* f[VECS]; half *kr, *vr; };
    // Formats with a kernel here: those of the drafters seen so far, and Q8_0 for everything else.
    template <class Fn> static void kernel(uint32_t type, Fn&& fn) { bool done = false; [&]<MFmt... F>(Formats<F...>) { (void)((type == MTr<F>::type ? (fn.template operator()<F>(), done = true) : false) || ...); }(Formats<MFmt::Q3_K, MFmt::Q4_K, MFmt::Q5_K, MFmt::Q6_K, MFmt::IQ2_XXS, MFmt::IQ2_S, MFmt::IQ3_S, MFmt::Q4_0>{}); if (!done) fn.template operator()<MFmt::Q8_0>(); }
    static std::string in(int l, const char* n) { return "blk." + std::to_string(l) + "." + n; }

    sycl::queue q; Gguf f; float eps = 1e-6f; double base = 1e7; Layer L[LAYERS]; Matrix fc, sel; std::unordered_map<uint32_t, uint8_t*> tables; const float *enc, *fin; int* map; std::vector<int> to_target; std::unordered_map<int, int> from_target; std::vector<uint8_t> tab[2]; uint32_t tab_type[2]; size_t tab_row[2];
    ActM T, FA, A, AO, AF; float *FO, *KO, *VO, *X, *Y, *HN, *DY, *QO, *AV, *G, *U, *SEL, *V1, *V2; int *I1, *I2; Rot *R, *host_r; float *host_x, *host_sel, *host_v; int* host_i; int cap, slot = 0, lo = 0, hi = 0, mask = 0; std::vector<float> mask_row;

    // Places everything in PARTS blocks of memory, one for each layer and one for the rest, and returns their sizes. With at = null it only counts.
    std::vector<uint64_t> layout(uint8_t* const* at, int batch) {
        std::vector<uint64_t> sizes(PARTS); int part = LAYERS; auto take = [&]<class X>(X*& p, size_t n) { uint64_t& used = sizes[part]; p = at ? reinterpret_cast<std::remove_const_t<X>*>(at[part] + used) : nullptr; used = (used + n * sizeof(X) + 63) & ~uint64_t(63); }; auto act = [&](ActM& a, size_t n, int k) { n = (n + 7) / 8 * 8; take(a.q, n * k); take(a.d, n * (k / 128)); take(a.s, n * (k / 16)); };
        auto mat = [&](Matrix& w, const Mat& m, const std::string& n) { w.K = m.K; w.N = m.N; const uint32_t type = f.at(n).type; kernel(type, [&]<MFmt F> { w.type = MTr<F>::type; take(w.p, m_bytes<F>(m.N, m.K)); }); };
        mat(fc, kFc, kFc.name); mat(sel, kSel, kSel.name); take(enc, E); take(fin, E); take(map, words());
        for (auto& l : L) { part = int(&l - L); for (int i = 0; i < MATS; i++) if (!no_mat(i)) mat(l.w[i], kLayer[i], in(part, kLayer[i].name)); for (int i = 0; i < VECS; i++) if (!no_vec(i)) take(l.f[i], kVecN[i]); take(l.kr, size_t(RING) * KV); take(l.vr, size_t(RING) * KV); } part = LAYERS;
        cap = std::max(batch, 32); const size_t s = std::min(cap, SLICE), n1 = size_t(BLOCK) * ((words() + PIECE - 1) / PIECE) * TOP; act(T, cap, TAPS * E); act(FA, s, E); take(FO, s * E); take(KO, s * KV); take(VO, s * KV); take(R, std::max<size_t>(cap, 64 * BLOCK));
        take(X, BLOCK * E); take(Y, BLOCK * E); take(HN, BLOCK * E); take(DY, BLOCK * DYN); take(QO, BLOCK * AD); take(AV, BLOCK * AD); take(G, BLOCK * FF); take(U, BLOCK * FF); take(SEL, BLOCK * (PLAIN ? OWN : RANK)); act(A, BLOCK, E); act(AO, BLOCK, AD); act(AF, BLOCK, FF);
        take(V1, n1); take(I1, n1); take(V2, n1 / PIECE * TOP + BLOCK * TOP); take(I2, n1 / PIECE * TOP + BLOCK * TOP); return sizes;
    }
    std::vector<uint8_t> read(const Tensor& t) { std::vector<uint8_t> b(t.bytes); f.read(t.offset, b.data(), t.bytes); return b; }
    void put(const Mat& m, const std::string& n, const Matrix& to) {
        const Tensor& t = f.at(n); if (t.dims.size() != 2 || t.dims[0] != uint64_t(m.K) || t.dims[1] != uint64_t(m.N)) throw std::runtime_error(f.path + ": " + n + " has another shape than DFlash2 for this model"); auto src = read(t);
        kernel(t.type, [&]<MFmt F> {
            if (t.type != MTr<F>::type) { std::vector<uint8_t> q8(size_t(m.N) * m.K / 32 * 34); parallel_for(m.N, [&](int r) { std::vector<float> v(m.K); any_row(t.type, src.data() + r * (t.bytes / m.N), m.K, v.data()); to_q8(v.data(), m.K, q8.data() + size_t(r) * m.K / 32 * 34); }, 12); src.swap(q8); }
            const size_t size = m_bytes<F>(m.N, m.K), rb = src.size() / m.N; const int U = m.K / 256; std::unique_ptr<uint8_t, std::function<void(uint8_t*)>> host(sycl::malloc_host<uint8_t>(size, q), [&](uint8_t* p) { sycl::free(p, q); }); if (!host) throw std::runtime_error("no memory to load the drafter");
            std::memset(host.get(), 0, size); parallel_for((m.N + 15) / 16, [&](int g) { for (int r = g * 16; r < std::min(m.N, g * 16 + 16); r++) for (int u = 0; u < U; u++) m_pack<F>(src.data() + r * rb + u * (rb / U), host.get() + (size_t(g) * U + u) * m_unit<F>(), r % 16); }, 12);
            q.memcpy(const_cast<uint8_t*>(to.p), host.get(), size).wait_and_throw(); if (const auto v = m_table_data(to.type); !v.empty() && !tables.count(to.type)) { auto* p = sycl::malloc_device<uint8_t>(v.size(), q); if (!p) throw std::runtime_error("no memory for the drafter"); q.memcpy(p, v.data(), v.size()).wait_and_throw(); tables[to.type] = p; } });
    }
    void put_f(const std::string& n, int N, const float* to) { const Tensor& t = f.at(n); if (t.type != 0 || t.bytes != uint64_t(N) * 4) throw std::runtime_error(f.path + ": " + n + " should be " + std::to_string(N) + " floats"); const auto b = read(t); q.memcpy(const_cast<float*>(to), b.data(), b.size()).wait_and_throw(); }
    // w times n tokens: some blocks of 8, or a multiple of 16 from a prompt.
    void mul(const Matrix& w, ActM x, int n, float* y) { kernel(w.type, [&]<MFmt F> { const void* tab = tables.count(w.type) ? tables.at(w.type) : nullptr; if constexpr (BLOCK == 16) if (n == 16) { mixed_mv16<F>(q, w.p, w.N, w.K, w.K <= 8192 && w.K / 256 % 13 ? 8 : w.K / 256 % 26 ? 13 : w.K > 8192 ? 26 : 13, x, y, tab); return; } if (n % 16 == 0) mixed_batch<F>(q, w.p, w.N, w.K, x, n, y, tab); else for (int t = 0; t < n; t += 8) mixed_mv<F, 8>(q, w.p, w.N, w.K, mixed_split(w.K, w.N), from(x, t, w.K), y + size_t(t) * w.N, tab); }); }
    static ActM from(ActM a, int t, int K) { return {a.q + size_t(t) * K, a.d + size_t(t) * (K / 128), a.s + size_t(t) * (K / 16)}; }  // from token t on, a multiple of 8
    void turns(Rot* r, int pos, int rope, int n) { for (int i = 0; i < n; i++) { r[i].pos = pos + i; for (int j = 0; j < D / 2; j++) { const double a = double(rope + i) * std::pow(base, -double(j) / (D / 2)); r[i].c[j] = float(std::cos(a)); r[i].s[j] = float(std::sin(a)); } } }
    void table_row(int which, size_t id, float* out) const { any_row(tab_type[which], tab[which].data() + size_t(id) * tab_row[which], RANK, out); }

public:
    static constexpr int PARTS = LAYERS + 1;
    // own: it has a vocabulary of its own. Otherwise its token ids are the big model's, and draft_vocab.bin beside it may name the only ones worth guessing.
    bool own = true; size_t row_of(int i) const { return own ? size_t(i) : size_t(to_target[size_t(i)]); }
    Flash(sycl::queue qq, const std::string& path) : q(qq), f(path, false, "DF2P") {
        for (auto& [_, t] : f.tensors) while (t.dims.size() > 1 && t.dims.back() == 1) t.dims.pop_back();  // some files always write four dimensions
        if (f.foreign) { read_pack(f); own = false; } if (PLAIN) own = false; if (auto it = f.ints.find("tokenizer.ggml.mask_token_id"); it != f.ints.end() && (PLAIN || !f.ints.count("dflash.mask_token_id"))) f.ints["dflash.mask_token_id"] = it->second;
        auto want = [&](const char* k, int v) { if (f.arch_int(k, -1) != v) throw std::runtime_error(path + ": " + k + " is not " + std::to_string(v) + ", this drafter is not supported"); };
        want("block_count", LAYERS); want("embedding_length", E); want("feed_forward_length", FF); want("attention.head_count", H); want("attention.head_count_kv", KVH); want("block_size", BLOCK); if (!PLAIN) { want("conv_kernel_size", 2); want("conv_group_size", 16); want("selector_rank", RANK); want("selector_top_k", TOP); } want("attention.sliding_window", SWA);
        if (auto it = f.floats.find("dflash.attention.layer_norm_rms_epsilon"); it != f.floats.end()) eps = float(it->second); if (auto it = f.floats.find("dflash.rope.freq_base"); it != f.floats.end()) base = double(it->second);
    }
    ~Flash() { for (auto& [_, p] : tables) sycl::free(p, q); }
    std::vector<uint64_t> parts(int batch) { return layout(nullptr, batch); }
    // embed(id, out) gives the big model's embedding. tokens: its vocabulary.
    template <class Embed> void load(uint8_t* const* at, int batch, const std::vector<std::string>& tokens, Embed embed) {
        layout(at, batch); put(kFc, kFc.name, fc); put(kSel, kSel.name, sel); put_f("enc.output_norm.weight", E, enc); put_f("output_norm.weight", E, fin);
        for (int l = 0; l < LAYERS; l++) { for (int i = 0; i < MATS; i++) if (!no_mat(i)) put(kLayer[i], in(l, kLayer[i].name), L[l].w[i]); for (int i = 0; i < VECS; i++) if (!no_vec(i)) put_f(in(l, kVec[i]), kVecN[i], L[l].f[i]); }
        if (PLAIN) { const Tensor& t = f.at("d2t"); if (t.type != 27 || t.bytes != uint64_t(OWN) * 8) throw std::runtime_error(path() + ": bad list of tokens"); const auto b = read(t); for (int i = 0; i < OWN; i++) { int64_t id; std::memcpy(&id, b.data() + size_t(i) * 8, 8); if (id < 0 || size_t(id) >= tokens.size()) throw std::runtime_error(path() + ": bad list of tokens"); to_target.push_back(int(id)); } }
        else for (int i = 0; i < 2; i++) { const Tensor& t = f.at(i ? "selector_successor.weight" : "selector_predecessor.weight"); if (t.dims[0] != RANK) throw std::runtime_error(path() + ": bad pair table"); tab[i] = read(t); tab_type[i] = t.type; tab_row[i] = t.bytes / t.dims[1]; }
        if (!own && !PLAIN) { if (f.at("selector_successor.weight").dims[1] != tokens.size()) throw std::runtime_error(path() + ": the drafter's vocabulary is not this model's"); std::ifstream v(std::filesystem::path(path()).parent_path() / "draft_vocab.bin", std::ios::binary); for (int32_t id; v.read(reinterpret_cast<char*>(&id), 4);) if (id >= 0 && size_t(id) < tokens.size()) to_target.push_back(id); if (to_target.empty()) for (size_t i = 0; i < tokens.size(); i++) to_target.push_back(int(i)); }
        static const std::vector<std::string> none; const auto& mine = own ? f.str_arrays.at("tokenizer.ggml.tokens") : none; if (own && mine.size() != f.at("selector_successor.weight").dims[1]) throw std::runtime_error(path() + ": vocabulary and pair table differ"); std::unordered_map<std::string, int> ids; for (size_t i = 0; i < tokens.size(); i++) ids.emplace(tokens[i], int(i));
        for (size_t i = 0; i < mine.size(); i++) { auto it = ids.find(mine[i]); if (it == ids.end()) throw std::runtime_error(path() + ": its token '" + mine[i] + "' is not in this model"); to_target.push_back(it->second); from_target.emplace(it->second, int(i)); }
        q.memcpy(map, to_target.data(), to_target.size() * 4).wait_and_throw(); const int64_t mk = f.arch_int("mask_token_id", -1); if (mk < 0 || size_t(mk) >= (own ? mine : tokens).size()) throw std::runtime_error(path() + ": no mask token"); mask_row.resize(E); embed(own ? to_target[size_t(mk)] : int(mk), mask_row.data());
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
        for (int s = 0; s < n; s += SLICE) { const int k = std::min(SLICE, n - s), k8 = (k + 7) / 8 * 8; mul(fc, from(T, s, TAPS * E), k8, FO); norm(q, k8, FO, nullptr, enc, eps, FA, nullptr);
            for (auto& l : L) { mul(l.w[K], FA, k8, KO); mul(l.w[V], FA, k8, VO); store_kv(q, k, KO, VO, l.f[NK], d + s, eps, l.kr, l.vr); } }
        if (pos != hi) lo = pos; hi = pos + n; lo = std::max(lo, hi + BLOCK - RING);
    }
    // Guesses BLOCK - 1 tokens to follow `token`, which stands at pos. head(x): the big model's output matrix, from the last hidden states to floats [BLOCK][vocab].
    float sure[BLOCK] = {};  // how likely each guess of the last round is, among the best few, by the drafter itself
    template <class Embed, class Head> void guess(int token, int pos, int rope, int vocab, Embed embed, Head head, int* out) {
        embed(token, host_x); for (int i = 1; i < BLOCK; i++) std::copy(mask_row.begin(), mask_row.end(), host_x + i * E); q.memcpy(X, host_x, size_t(BLOCK) * E * 4);
        slot = (slot + 1) % 64; Rot *h = host_r + slot * BLOCK, *d = R + slot * BLOCK; turns(h, pos, rope, BLOCK); q.memcpy(d, h, BLOCK * sizeof(Rot)); const ActM none{nullptr, nullptr, nullptr};
        for (int i = 0; i < LAYERS; i++) { auto& l = L[i];
            norm(q, BLOCK, X, i ? Y : nullptr, l.f[NAttn], eps, A, HN); if (!PLAIN) { mul(l.w[AConv], A, BLOCK, DY); mix(q, HN, DY, l.f[BAttn], 0, A, nullptr); } mul(l.w[Q], A, BLOCK, QO); mul(l.w[K], A, BLOCK, KO); mul(l.w[V], A, BLOCK, VO);
            store_kv(q, BLOCK, KO, VO, l.f[NK], d, eps, l.kr, l.vr); attend(q, QO, l.f[NQ], d, eps, l.kr, l.vr, lo, AV, PLAIN && i == LAYERS - 1 ? RING - BLOCK : SWA); { const float* a = AV; to_int8<AD, AD>(q, BLOCK, AO, [=](size_t j) { return a[j]; }); } mul(l.w[Out], AO, BLOCK, PLAIN ? Y : HN); if (!PLAIN) mix(q, HN, DY, l.f[BAttn], 1, none, Y);
            norm(q, BLOCK, X, Y, l.f[NFfn], eps, A, HN); if (!PLAIN) { mul(l.w[FConv], A, BLOCK, DY); mix(q, HN, DY, l.f[BFfn], 0, A, nullptr); } mul(l.w[Gate], A, BLOCK, G); mul(l.w[Up], A, BLOCK, U); { const float *g = G, *u = U; to_int8<FF, FF>(q, BLOCK, AF, [=](size_t j) { return silu(g[j]) * u[j]; }); }
            mul(l.w[Down], AF, BLOCK, PLAIN ? Y : HN); if (!PLAIN) mix(q, HN, DY, l.f[BFfn], 1, none, Y); }
        norm(q, BLOCK, X, Y, fin, eps, A, HN); mul(sel, A, BLOCK, SEL); const float* lg = PLAIN ? SEL : head(HN); const int n0 = int(to_target.size()), n1 = (n0 + PIECE - 1) / PIECE * TOP, n2 = (n1 + PIECE - 1) / PIECE * TOP; { const int* m = map; best(q, n0, [=](int t, int i) { return PLAIN ? lg[size_t(t) * OWN + i] : lg[size_t(t) * vocab + m[i]]; }, [](int, int i) { return i; }, V1, I1); }
        { const float* v = V1; const int* w = I1; best(q, n1, [=](int t, int i) { return v[t * n1 + i]; }, [=](int t, int i) { return w[t * n1 + i]; }, V2, I2); } q.memcpy(host_v, V2, size_t(BLOCK) * n2 * 4); q.memcpy(host_i, I2, size_t(BLOCK) * n2 * 4); if (!PLAIN) q.memcpy(host_sel, SEL, BLOCK * RANK * 4); q.wait_and_throw();
        auto it = from_target.find(token); int64_t before = PLAIN ? -1 : !own ? token : it == from_target.end() ? -1 : it->second; float a[RANK], b[RANK]; std::vector<int> ord(n2);
        for (int t = 1; t < BLOCK; t++) { const float* v = host_v + t * n2; const int* id = host_i + t * n2; for (int i = 0; i < n2; i++) ord[i] = i; std::partial_sort(ord.begin(), ord.begin() + TOP, ord.end(), [&](int x, int y) { return v[x] > v[y]; });
            if (before >= 0) { table_row(0, size_t(before), a); for (int r = 0; r < RANK; r++) a[r] *= host_sel[t * RANK + r]; } float top = -INFINITY, all[TOP]; int pick = id[ord[0]];  // a token the drafter does not know has no pair scores
            for (int c = 0; c < TOP; c++) { const int j = ord[c]; float s = v[j]; if (before >= 0) { table_row(1, row_of(id[j]), b); for (int r = 0; r < RANK; r++) s += a[r] * b[r]; } all[c] = s; if (s > top) { top = s; pick = id[j]; } } { float sum = 0; for (int c = 0; c < TOP; c++) sum += std::exp(all[c] - top); sure[t] = 1 / sum; } if (!PLAIN) before = int64_t(row_of(pick)); out[t - 1] = to_target[size_t(pick)]; }
    }
};
}; // Sized
} // namespace flash
} // namespace b4a
